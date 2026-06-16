use crossterm::event::{Event, KeyCode, poll, read};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use filuplex::context::{Context, GpuPref};
use filuplex::ops::{BuiltInShaderType, GpuBuffer, Operation};
use mnist::{Mnist, MnistBuilder};
use rand::Rng;
use rustyline::{Config, DefaultEditor};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use std::thread;

const INPUT_SIZE: usize = 784;
const HIDDEN_SIZE: usize = 512;
const OUTPUT_SIZE: usize = 10;
const TRAIN_SAMPLES: usize = 60_000;
const WEIGHTS_FILE: &str = "weights.bin";
const ROLLING_WINDOW: usize = 1000;

#[derive(Serialize, Deserialize)]
struct Weights {
    input_w: Vec<f32>,
    hidden_w: Vec<f32>,
    iteration: usize,
}

struct SharedState {
    running: bool,
    stop_requested: bool,
    save_requested: bool,
    load_requested: bool,
    input_w: Vec<f32>,
    hidden_w: Vec<f32>,
    iteration: usize,
    recent: Vec<(usize, usize)>,
    recent_pos: usize,
    recent_full: bool,
}

impl SharedState {
    fn new(input_w: Vec<f32>, hidden_w: Vec<f32>) -> Self {
        SharedState {
            running: false,
            stop_requested: false,
            save_requested: false,
            load_requested: false,
            input_w,
            hidden_w,
            iteration: 0,
            recent: vec![(0, 0); ROLLING_WINDOW],
            recent_pos: 0,
            recent_full: false,
        }
    }

    fn push_result(&mut self, pred: usize, label: usize) {
        self.recent[self.recent_pos] = (pred, label);
        self.recent_pos = (self.recent_pos + 1) % ROLLING_WINDOW;
        if self.recent_pos == 0 {
            self.recent_full = true;
        }
    }

    fn rolling_accuracy(&self) -> [f32; OUTPUT_SIZE] {
        let len = if self.recent_full {
            ROLLING_WINDOW
        } else {
            self.recent_pos
        };
        let mut counts = [0usize; OUTPUT_SIZE];
        let mut hits = [0usize; OUTPUT_SIZE];
        for i in 0..len {
            let (pred, label) = self.recent[i];
            counts[label] += 1;
            if pred == label {
                hits[label] += 1;
            }
        }
        let mut acc = [0.0f32; OUTPUT_SIZE];
        for j in 0..OUTPUT_SIZE {
            if counts[j] > 0 {
                acc[j] = hits[j] as f32 / counts[j] as f32 * 100.0;
            }
        }
        acc
    }

    fn reset_rolling(&mut self) {
        self.recent = vec![(0, 0); ROLLING_WINDOW];
        self.recent_pos = 0;
        self.recent_full = false;
    }
}

fn init_weights(rng: &mut impl Rng) -> (Vec<f32>, Vec<f32>) {
    let mut iw = vec![0.0f32; INPUT_SIZE * HIDDEN_SIZE];
    let mut hw = vec![0.0f32; HIDDEN_SIZE * OUTPUT_SIZE];
    for x in iw.iter_mut() {
        *x = rng.gen_range(-0.01..0.01);
    }
    for x in hw.iter_mut() {
        *x = rng.gen_range(-0.01..0.01);
    }
    (iw, hw)
}

fn save_weights(s: &SharedState) -> io::Result<()> {
    let w = Weights {
        input_w: s.input_w.clone(),
        hidden_w: s.hidden_w.clone(),
        iteration: s.iteration,
    };
    let encoded =
        bincode::serialize(&w).map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;
    File::create(WEIGHTS_FILE)?.write_all(&encoded)?;
    Ok(())
}

fn load_weights() -> Result<Weights, String> {
    let data = std::fs::read(WEIGHTS_FILE)
        .map_err(|e| format!("Cannot read '{}': {}", WEIGHTS_FILE, e))?;
    bincode::deserialize(&data).map_err(|e| format!("Corrupt weights file: {}", e))
}

fn print_accuracy(acc: &[f32; OUTPUT_SIZE], iter: usize) {
    println!(
        "\n--- Accuracy (last {} samples, iter {}) ---",
        ROLLING_WINDOW, iter
    );
    let overall: f32 = acc.iter().sum::<f32>() / OUTPUT_SIZE as f32;
    for j in 0..OUTPUT_SIZE {
        println!("  Digit {}: {:>5.1}%", j, acc[j]);
    }
    println!("  Overall:  {:>5.1}%", overall);
    println!("--------------------------------------------");
}

fn main() {
    let learn_rate: f32 = 0.001;
    let mut rng = rand::thread_rng();

    let (iw, hw) = init_weights(&mut rng);
    let state = Arc::new(Mutex::new(SharedState::new(iw.clone(), hw.clone())));

    let Mnist {
        trn_img, trn_lbl, ..
    } = MnistBuilder::new()
        .label_format_digit()
        .training_set_length(TRAIN_SAMPLES as u32)
        .base_path("data")
        .finalize();

    let ctx = Arc::new(Context::new(GpuPref::Default));

    // Operations
    let op_matmul = Operation::new(&ctx, BuiltInShaderType::MatrisMul);
    let op_matmul_t = Operation::new(&ctx, BuiltInShaderType::MatrisMulTransposedB);
    let op_softmax = Operation::new(&ctx, BuiltInShaderType::Softmax);
    let op_sig = Operation::new(&ctx, BuiltInShaderType::Sigmoid);
    let op_sig_der = Operation::new(&ctx, BuiltInShaderType::SigmoidDerivative);
    let op_sub = Operation::new(&ctx, BuiltInShaderType::Subtraction);
    let op_add = Operation::new(&ctx, BuiltInShaderType::Addition);
    let op_mul = Operation::new(&ctx, BuiltInShaderType::Multiply);
    let op_div = Operation::new(&ctx, BuiltInShaderType::Division);
    let op_sqrt = Operation::new(&ctx, BuiltInShaderType::Sqrt);

    let state_train = state.clone();
    let ctx_worker = ctx.clone();

    thread::spawn(move || {
        let buf_eps_1 = GpuBuffer::from_cpu(&vec![1e-8f32; INPUT_SIZE * HIDDEN_SIZE], &ctx_worker);
        let buf_eps_2 = GpuBuffer::from_cpu(&vec![1e-8f32; HIDDEN_SIZE * OUTPUT_SIZE], &ctx_worker);
        let buf_decay_1 = GpuBuffer::from_cpu(&vec![0.9f32; INPUT_SIZE * HIDDEN_SIZE], &ctx_worker);
        let buf_decay_2 =
            GpuBuffer::from_cpu(&vec![0.9f32; HIDDEN_SIZE * OUTPUT_SIZE], &ctx_worker);
        let buf_rev_dec_1 =
            GpuBuffer::from_cpu(&vec![0.1f32; INPUT_SIZE * HIDDEN_SIZE], &ctx_worker);
        let buf_rev_dec_2 =
            GpuBuffer::from_cpu(&vec![0.1f32; HIDDEN_SIZE * OUTPUT_SIZE], &ctx_worker);
        let buf_lr_1 =
            GpuBuffer::from_cpu(&vec![learn_rate; INPUT_SIZE * HIDDEN_SIZE], &ctx_worker);
        let buf_lr_2 =
            GpuBuffer::from_cpu(&vec![learn_rate; HIDDEN_SIZE * OUTPUT_SIZE], &ctx_worker);

        let mut g_iw = GpuBuffer::from_cpu(&iw, &ctx_worker);
        let mut g_hw = GpuBuffer::from_cpu(&hw, &ctx_worker);
        let mut g_cache_w1 =
            GpuBuffer::from_cpu(&vec![0.0f32; INPUT_SIZE * HIDDEN_SIZE], &ctx_worker);
        let mut g_cache_w2 =
            GpuBuffer::from_cpu(&vec![0.0f32; HIDDEN_SIZE * OUTPUT_SIZE], &ctx_worker);

        loop {
            let (running, i) = {
                let s = state_train.lock().unwrap();
                (s.running, s.iteration)
            };

            if !running {
                thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }

            {
                let mut s = state_train.lock().unwrap();
                if s.load_requested {
                    if let Ok(w) = load_weights() {
                        g_iw = GpuBuffer::from_cpu(&w.input_w, &ctx_worker);
                        g_hw = GpuBuffer::from_cpu(&w.hidden_w, &ctx_worker);
                        s.iteration = w.iteration;
                        s.reset_rolling();
                    }
                    s.load_requested = false;
                    continue;
                }
                if s.save_requested {
                    s.input_w = g_iw.to_cpu(&ctx_worker);
                    s.hidden_w = g_hw.to_cpu(&ctx_worker);
                    let _ = save_weights(&s);
                    s.save_requested = false;
                }
            }

            let index = i % TRAIN_SAMPLES;
            let img_start = index * INPUT_SIZE;
            let mnist_data: Vec<f32> = trn_img[img_start..img_start + INPUT_SIZE]
                .iter()
                .map(|&x| x as f32 / 255.0)
                .collect();
            let mut target = vec![0.0f32; OUTPUT_SIZE];
            target[trn_lbl[index] as usize] = 1.0;

            let b_mnist = GpuBuffer::from_cpu(&mnist_data, &ctx_worker);
            let b_target = GpuBuffer::from_cpu(&target, &ctx_worker);

            // --- FORWARD ---
            let l1 = op_matmul.run_matmul(&b_mnist, &g_iw, 1, 784, 512);
            let l1_s = op_sig.run_fn(&l1);
            let l2 = op_matmul.run_matmul(&l1_s, &g_hw, 1, 512, 10);
            let output = op_softmax.run_fn(&l2);

            // --- BACKPROP ---
            let out_err = op_sub.run(&output, &b_target);
            let dw2 = op_matmul_t.run_matmul(&l1_s, &out_err, 512, 1, 10);
            let hid_err = op_mul.run(
                &op_matmul.run_matmul(&out_err, &g_hw, 1, 10, 512),
                &op_sig_der.run_fn(&l1),
            );
            let dw1 = op_matmul_t.run_matmul(&b_mnist, &hid_err, 784, 1, 512);

            // --- RMSPROP UPDATES  ---
            g_cache_w2 = op_add.run(
                &op_mul.run(&g_cache_w2, &buf_decay_2),
                &op_mul.run(&op_mul.run(&dw2, &dw2), &buf_rev_dec_2),
            );
            g_hw = op_sub.run(
                &g_hw,
                &op_mul.run(
                    &dw2,
                    &op_div.run(
                        &buf_lr_2,
                        &op_add.run(&op_sqrt.run_fn(&g_cache_w2), &buf_eps_2),
                    ),
                ),
            );

            g_cache_w1 = op_add.run(
                &op_mul.run(&g_cache_w1, &buf_decay_1),
                &op_mul.run(&op_mul.run(&dw1, &dw1), &buf_rev_dec_1),
            );
            g_iw = op_sub.run(
                &g_iw,
                &op_mul.run(
                    &dw1,
                    &op_div.run(
                        &buf_lr_1,
                        &op_add.run(&op_sqrt.run_fn(&g_cache_w1), &buf_eps_1),
                    ),
                ),
            );

            let out_vec = output.to_cpu(&ctx_worker);
            let pred = out_vec
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            let mut s = state_train.lock().unwrap();
            s.iteration = i + 1;
            s.push_result(pred, trn_lbl[index] as usize);
        }
    });

    let mut rl = DefaultEditor::with_config(Config::builder().build()).unwrap();
    println!(
        "HIDDEN_SIZE={} | Commands: run | stop | load | save | print | clear | exit",
        HIDDEN_SIZE
    );

    loop {
        let line = rl.readline("filuplex> ");
        match line {
            Ok(input) => {
                let cmd = input.trim().to_lowercase();
                if cmd.is_empty() {
                    continue;
                }
                let _ = rl.add_history_entry(cmd.as_str());

                let mut s = state.lock().unwrap();
                match cmd.as_str() {
                    "run" => {
                        s.running = true;
                        s.stop_requested = false;
                        println!("Started.");
                    }
                    "stop" => {
                        s.stop_requested = true;
                    }
                    "save" => {
                        if s.running {
                            s.save_requested = true;
                            println!("Will save next iter.");
                        } else {
                            save_weights(&s).unwrap();
                            println!("Saved.");
                        }
                    }
                    "load" => {
                        if s.running {
                            s.stop_requested = true;
                            s.load_requested = true;
                        } else {
                            if let Ok(w) = load_weights() {
                                s.input_w = w.input_w;
                                s.hidden_w = w.hidden_w;
                                s.iteration = w.iteration;
                                s.reset_rolling();
                                println!("Loaded.");
                            }
                        }
                    }
                    "print" => {
                        drop(s);
                        enable_raw_mode().unwrap();
                        loop {
                            let (acc, iter) = {
                                let s_lock = state.lock().unwrap();
                                (s_lock.rolling_accuracy(), s_lock.iteration)
                            };
                            disable_raw_mode().unwrap();
                            print!("\x1B[2J\x1B[1;1H");
                            print_accuracy(&acc, iter);
                            println!("\n[Live] Cikmak icin 'e' tusuna bas...");
                            enable_raw_mode().unwrap();

                            if poll(std::time::Duration::from_millis(500)).unwrap() {
                                if let Event::Key(key) = read().unwrap() {
                                    if key.code == KeyCode::Char('e')
                                        || key.code == KeyCode::Char('E')
                                    {
                                        break;
                                    }
                                }
                            }
                        }
                        disable_raw_mode().unwrap();
                    }
                    "clear" => {
                        print!("\x1B[2J\x1B[1;1H");
                        io::stdout().flush().unwrap();
                    }
                    "exit" => std::process::exit(0),
                    _ => println!("Unknown: {}", cmd),
                }
            }
            Err(_) => break,
        }
    }
}
