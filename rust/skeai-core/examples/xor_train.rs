use skeai_core::mlp::Mlp;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let inputs = vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]];
    let targets = vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]];
    let mut model = Mlp::new(2, 8, 1, 42)?;
    let initial_loss = model.mean_loss(&inputs, &targets)?;
    const EPOCHS: usize = 12_000;
    let start = Instant::now();
    for _ in 0..EPOCHS {
        for (input, target) in inputs.iter().zip(&targets) {
            model.train_sample(input, target, 0.7)?;
        }
    }
    let elapsed = start.elapsed();
    let final_loss = model.mean_loss(&inputs, &targets)?;
    println!("SkeAI first learning experiment: XOR");
    println!("Network: 2 inputs -> 8 tanh neurons -> 1 sigmoid output");
    println!("Epochs: {EPOCHS}");
    println!("Initial loss: {initial_loss:.6}");
    println!("Final loss:   {final_loss:.6}");
    println!("Training time: {:.3} ms", elapsed.as_secs_f64() * 1000.0);
    println!("\nPredictions:");
    for (input, target) in inputs.iter().zip(&targets) {
        let probability = model.predict(input)?[0];
        println!("{input:?} -> {probability:.4} (class {}, expected {})",
            usize::from(probability >= 0.5), usize::from(target[0] >= 0.5));
    }
    if final_loss >= initial_loss * 0.2 {
        return Err("training did not reduce XOR loss enough".into());
    }
    Ok(())
}
