//! First trainable SkeAI model: a one-hidden-layer multilayer perceptron.
use std::error::Error;
use std::fmt::{Display, Formatter};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MlpError {
    EmptyLayer,
    InputLength { expected: usize, actual: usize },
    TargetLength { expected: usize, actual: usize },
    DatasetLengthMismatch,
    InvalidLearningRate,
}
impl Display for MlpError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyLayer => write!(f, "network layer sizes must be non-zero"),
            Self::InputLength { expected, actual } => write!(f, "input length mismatch: expected {expected}, got {actual}"),
            Self::TargetLength { expected, actual } => write!(f, "target length mismatch: expected {expected}, got {actual}"),
            Self::DatasetLengthMismatch => write!(f, "dataset inputs and targets must match and be non-empty"),
            Self::InvalidLearningRate => write!(f, "learning rate must be finite and positive"),
        }
    }
}
impl Error for MlpError {}

/// Fully-connected network with a tanh hidden layer and sigmoid output layer.
#[derive(Debug, Clone)]
pub struct Mlp {
    input_size: usize,
    hidden_size: usize,
    output_size: usize,
    hidden_weights: Vec<f64>,
    hidden_biases: Vec<f64>,
    output_weights: Vec<f64>,
    output_biases: Vec<f64>,
}

impl Mlp {
    pub fn new(input_size: usize, hidden_size: usize, output_size: usize, seed: u64) -> Result<Self, MlpError> {
        if input_size == 0 || hidden_size == 0 || output_size == 0 {
            return Err(MlpError::EmptyLayer);
        }
        let mut state = if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed };
        let hidden_scale = (6.0 / (input_size + hidden_size) as f64).sqrt();
        let output_scale = (6.0 / (hidden_size + output_size) as f64).sqrt();
        let mut next_weight = |scale: f64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64 * 2.0 - 1.0) * scale
        };
        let hidden_weights = (0..hidden_size * input_size).map(|_| next_weight(hidden_scale)).collect();
        let output_weights = (0..output_size * hidden_size).map(|_| next_weight(output_scale)).collect();
        Ok(Self {
            input_size, hidden_size, output_size, hidden_weights,
            hidden_biases: vec![0.0; hidden_size], output_weights,
            output_biases: vec![0.0; output_size],
        })
    }

    pub fn predict(&self, input: &[f64]) -> Result<Vec<f64>, MlpError> {
        self.validate_input(input)?;
        let hidden = self.hidden_activation(input);
        Ok(self.output_activation(&hidden))
    }

    /// One online SGD step using half mean-squared error.
    pub fn train_sample(&mut self, input: &[f64], target: &[f64], learning_rate: f64) -> Result<f64, MlpError> {
        self.validate_input(input)?;
        if target.len() != self.output_size {
            return Err(MlpError::TargetLength { expected: self.output_size, actual: target.len() });
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(MlpError::InvalidLearningRate);
        }

        let hidden = self.hidden_activation(input);
        let output = self.output_activation(&hidden);
        let loss = output.iter().zip(target)
            .map(|(prediction, expected)| 0.5 * (prediction - expected).powi(2))
            .sum::<f64>() / self.output_size as f64;

        let output_deltas: Vec<f64> = output.iter().zip(target)
            .map(|(prediction, expected)| (prediction - expected) * prediction * (1.0 - prediction))
            .collect();
        // Calculate hidden gradients before updating output weights.
        let hidden_deltas: Vec<f64> = (0..self.hidden_size).map(|h| {
            let propagated = (0..self.output_size)
                .map(|o| self.output_weights[o * self.hidden_size + h] * output_deltas[o])
                .sum::<f64>();
            propagated * (1.0 - hidden[h] * hidden[h])
        }).collect();

        for o in 0..self.output_size {
            for h in 0..self.hidden_size {
                self.output_weights[o * self.hidden_size + h] -= learning_rate * output_deltas[o] * hidden[h];
            }
            self.output_biases[o] -= learning_rate * output_deltas[o];
        }
        for h in 0..self.hidden_size {
            for i in 0..self.input_size {
                self.hidden_weights[h * self.input_size + i] -= learning_rate * hidden_deltas[h] * input[i];
            }
            self.hidden_biases[h] -= learning_rate * hidden_deltas[h];
        }
        Ok(loss)
    }

    /// Trains one epoch, shuffling sample order deterministically from the supplied seed.
    /// Returns the mean loss measured before each sample update.
    pub fn train_epoch(
        &mut self,
        inputs: &[Vec<f64>],
        targets: &[Vec<f64>],
        learning_rate: f64,
        shuffle_seed: u64,
    ) -> Result<f64, MlpError> {
        if inputs.is_empty() || inputs.len() != targets.len() {
            return Err(MlpError::DatasetLengthMismatch);
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(MlpError::InvalidLearningRate);
        }
        for (input, target) in inputs.iter().zip(targets) {
            self.validate_input(input)?;
            if target.len() != self.output_size {
                return Err(MlpError::TargetLength {
                    expected: self.output_size,
                    actual: target.len(),
                });
            }
        }

        let mut indices: Vec<usize> = (0..inputs.len()).collect();
        let mut state = if shuffle_seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            shuffle_seed
        };
        for index in (1..indices.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let swap_index = (state as usize) % (index + 1);
            indices.swap(index, swap_index);
        }

        let mut total_loss = 0.0;
        for index in indices {
            total_loss += self.train_sample(&inputs[index], &targets[index], learning_rate)?;
        }
        Ok(total_loss / inputs.len() as f64)
    }

    pub fn mean_loss(&self, inputs: &[Vec<f64>], targets: &[Vec<f64>]) -> Result<f64, MlpError> {
        if inputs.is_empty() || inputs.len() != targets.len() {
            return Err(MlpError::DatasetLengthMismatch);
        }
        let mut total = 0.0;
        for (input, target) in inputs.iter().zip(targets) {
            if target.len() != self.output_size {
                return Err(MlpError::TargetLength { expected: self.output_size, actual: target.len() });
            }
            let prediction = self.predict(input)?;
            total += prediction.iter().zip(target)
                .map(|(value, expected)| 0.5 * (value - expected).powi(2))
                .sum::<f64>() / self.output_size as f64;
        }
        Ok(total / inputs.len() as f64)
    }

    fn validate_input(&self, input: &[f64]) -> Result<(), MlpError> {
        if input.len() != self.input_size {
            return Err(MlpError::InputLength { expected: self.input_size, actual: input.len() });
        }
        Ok(())
    }
    fn hidden_activation(&self, input: &[f64]) -> Vec<f64> {
        (0..self.hidden_size).map(|h| {
            let sum = self.hidden_biases[h] + (0..self.input_size)
                .map(|i| self.hidden_weights[h * self.input_size + i] * input[i]).sum::<f64>();
            sum.tanh()
        }).collect()
    }
    fn output_activation(&self, hidden: &[f64]) -> Vec<f64> {
        (0..self.output_size).map(|o| {
            let sum = self.output_biases[o] + (0..self.hidden_size)
                .map(|h| self.output_weights[o * self.hidden_size + h] * hidden[h]).sum::<f64>();
            1.0 / (1.0 + (-sum).exp())
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_shapes_and_learning_rate() {
        assert_eq!(Mlp::new(2, 0, 1, 7).unwrap_err(), MlpError::EmptyLayer);
        let mut model = Mlp::new(2, 4, 1, 7).unwrap();
        assert!(matches!(model.predict(&[1.0]), Err(MlpError::InputLength { .. })));
        assert_eq!(model.train_sample(&[0.0, 1.0], &[1.0], 0.0), Err(MlpError::InvalidLearningRate));
    }
    #[test]
    fn learns_xor() {
        let inputs = vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]];
        let targets = vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]];
        let mut model = Mlp::new(2, 8, 1, 42).unwrap();
        let initial = model.mean_loss(&inputs, &targets).unwrap();
        for epoch in 0..12_000 {
            model
                .train_epoch(&inputs, &targets, 0.7, 42 + epoch as u64)
                .unwrap();
        }
        let final_loss = model.mean_loss(&inputs, &targets).unwrap();
        assert!(final_loss < initial * 0.2, "loss {initial} -> {final_loss}");
        for (input, target) in inputs.iter().zip(&targets) {
            assert_eq!(model.predict(input).unwrap()[0] >= 0.5, target[0] >= 0.5);
        }
    }
}
