"""
ITAI 4370 - Lab 5: Edge Computing Simulation with Lightweight Framework
Ethan Phan

Trains a baseline "cloud" classifier on synthetic IoT sensor data, then applies three
compression techniques (pruning / smaller architecture, INT8 quantization with TFLite,
and knowledge distillation) and compares accuracy, size and inference time on CPU.
"""
import os
import sys
import io
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from report_util import Report

log = io.StringIO()
def say(*a):
    print(*a, flush=True); print(*a, file=log)
def fig_path(n): return os.path.join(HERE, n)

say("TensorFlow version:", tf.__version__)
tf.config.set_visible_devices([], 'GPU')       # simulate a resource-constrained edge device
tf.random.set_seed(42); np.random.seed(42)

# ============================================================================ PART 1: dataset
say("\n" + "=" * 70 + "\nGENERATING IOT SENSOR DATASET\n" + "=" * 70)
X, y = make_classification(n_samples=10000, n_features=20, n_informative=15, n_redundant=5, n_classes=3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
say(f"Training samples: {X_train.shape[0]}\nTest samples: {X_test.shape[0]}\nFeatures: {X_train.shape[1]}\nClasses: {len(np.unique(y))}")

# ============================================================================ PART 2: baseline model
say("\n" + "=" * 70 + "\nTRAINING BASELINE (CLOUD) MODEL\n" + "=" * 70)
def create_baseline_model(input_shape, num_classes):
    return keras.Sequential([layers.Input(shape=(input_shape,)),
                             layers.Dense(128, activation='relu'), layers.Dropout(0.3),
                             layers.Dense(64, activation='relu'), layers.Dropout(0.3),
                             layers.Dense(32, activation='relu'),
                             layers.Dense(num_classes, activation='softmax')])
baseline_model = create_baseline_model(X_train.shape[1], 3)
baseline_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
s = io.StringIO(); baseline_model.summary(print_fn=lambda x: s.write(x + "\n")); say("\nBaseline Model Architecture:\n" + s.getvalue())
history = baseline_model.fit(X_train, y_train, validation_split=0.2, epochs=20, batch_size=32, verbose=0)
baseline_accuracy = baseline_model.evaluate(X_test, y_test, verbose=0)[1]
say(f"\nBaseline Model Accuracy: {baseline_accuracy:.4f}")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1); plt.plot(history.history['accuracy'], label='train'); plt.plot(history.history['val_accuracy'], label='validation')
plt.title('Baseline model accuracy'); plt.xlabel('Epoch'); plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2); plt.plot(history.history['loss'], label='train'); plt.plot(history.history['val_loss'], label='validation')
plt.title('Baseline model loss'); plt.xlabel('Epoch'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(fig_path('fig1_training.png'), dpi=140); plt.close()

# ============================================================================ PART 3: compression
say("\n" + "=" * 70 + "\nAPPLYING MODEL COMPRESSION TECHNIQUES\n" + "=" * 70)

# --- 1. "Pruned" model: same idea as removing half the neurons in each layer
say("\n1. PRUNED MODEL\n" + "-" * 70)
def create_pruned_model(input_shape, num_classes):
    return keras.Sequential([layers.Input(shape=(input_shape,)),
                             layers.Dense(64, activation='relu'), layers.Dropout(0.2),
                             layers.Dense(32, activation='relu'),
                             layers.Dense(num_classes, activation='softmax')])
pruned_model = create_pruned_model(X_train.shape[1], 3)
pruned_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
pruned_model.fit(X_train, y_train, validation_split=0.2, epochs=20, batch_size=32, verbose=0)
pruned_accuracy = pruned_model.evaluate(X_test, y_test, verbose=0)[1]
say(f"Pruned Model Accuracy: {pruned_accuracy:.4f}")

# --- 2. INT8 quantization with TFLite
say("\n2. QUANTIZED MODEL (INT8)\n" + "-" * 70)
converter = tf.lite.TFLiteConverter.from_keras_model(baseline_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
def representative_dataset():
    for i in range(100):
        yield [X_train[i:i + 1].astype(np.float32)]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
quantized_tflite_model = converter.convert()
with open(fig_path('quantized_model.tflite'), 'wb') as f:
    f.write(quantized_tflite_model)

interpreter = tf.lite.Interpreter(model_content=quantized_tflite_model)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details(); output_details = interpreter.get_output_details()
input_scale, input_zero_point = input_details[0]['quantization']
output_scale, output_zero_point = output_details[0]['quantization']

def tflite_predict(x):
    xq = np.clip(np.round(x / input_scale + input_zero_point), -128, 127).astype(np.int8)
    interpreter.set_tensor(input_details[0]['index'], xq[None, :])
    interpreter.invoke()
    out = interpreter.get_tensor(output_details[0]['index'])
    return (out.astype(np.float32) - output_zero_point) * output_scale

quantized_predictions = [int(np.argmax(tflite_predict(x))) for x in X_test]
quantized_accuracy = accuracy_score(y_test, quantized_predictions)
say(f"Quantized Model Accuracy: {quantized_accuracy:.4f}")

# --- 3. Knowledge distillation (student learns from the teacher's soft labels)
say("\n3. DISTILLED MODEL (Student Learning from Teacher)\n" + "-" * 70)
def create_student_model(input_shape, num_classes):
    return keras.Sequential([layers.Input(shape=(input_shape,)),
                             layers.Dense(32, activation='relu'), layers.Dense(16, activation='relu'),
                             layers.Dense(num_classes)])            # logits; softmax applied in the loss
temperature, alpha = 3.0, 0.5
teacher_logits = np.log(np.clip(baseline_model.predict(X_train, verbose=0), 1e-7, 1.0))
teacher_soft = tf.nn.softmax(teacher_logits / temperature).numpy()

class Distiller(keras.Model):
    def __init__(self, student): super().__init__(); self.student = student
    def call(self, x): return self.student(x)
    def train_step(self, data):
        x, (y_hard, y_soft) = data
        with tf.GradientTape() as tape:
            logits = self.student(x, training=True)
            student_loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y_hard, logits, from_logits=True))
            distill_loss = tf.reduce_mean(keras.losses.categorical_crossentropy(y_soft, tf.nn.softmax(logits / temperature))) * temperature ** 2
            loss = alpha * student_loss + (1 - alpha) * distill_loss
        grads = tape.gradient(loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))
        return {"loss": loss, "student_loss": student_loss, "distill_loss": distill_loss}

student_core = create_student_model(X_train.shape[1], 3)
distiller = Distiller(student_core); distiller.compile(optimizer='adam')
distiller.fit(X_train, (y_train, teacher_soft), epochs=20, batch_size=32, verbose=0)
# wrap the trained student with a softmax head so it is used like the other models
student_model = keras.Sequential([student_core, layers.Softmax()])
student_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
distilled_accuracy = student_model.evaluate(X_test, y_test, verbose=0)[1]
say(f"Distilled Model Accuracy: {distilled_accuracy:.4f}")
# the same tiny network trained on hard labels only, to see what distillation adds
plain_small = create_student_model(X_train.shape[1], 3)
plain_small = keras.Sequential([plain_small, layers.Softmax()])
plain_small.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
plain_small.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)
plain_small_accuracy = plain_small.evaluate(X_test, y_test, verbose=0)[1]
say(f"(Same small network trained without a teacher: {plain_small_accuracy:.4f})")

# ============================================================================ PART 4: edge inference simulation
say("\n" + "=" * 70 + "\nEDGE INFERENCE SIMULATION\n" + "=" * 70)
def measure_inference_time(model, data, n_runs=200):
    fn = tf.function(lambda x: model(x, training=False))
    x1 = tf.constant(data[:1].astype(np.float32)); fn(x1)      # warm up
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter(); fn(x1); times.append(time.perf_counter() - t0)
    return np.mean(times) * 1000
def get_model_size_kb(model):
    return model.count_params() * 4 / 1024                       # float32 weights

results = []
for name, model in {'Baseline (Cloud)': baseline_model, 'Pruned': pruned_model, 'Distilled': student_model}.items():
    row = {'Model': name, 'Accuracy': model.evaluate(X_test, y_test, verbose=0)[1],
           'Inference Time (ms)': measure_inference_time(model, X_test), 'Size (KB)': get_model_size_kb(model),
           'Parameters': model.count_params()}
    results.append(row)
    say(f"\n{name}:\n  Accuracy: {row['Accuracy']:.4f}\n  Inference Time: {row['Inference Time (ms)']:.3f} ms\n  Model Size: {row['Size (KB)']:.2f} KB\n  Parameters: {row['Parameters']:,}")

# quantized: measure real TFLite latency instead of guessing
x0 = X_test[0]; tflite_predict(x0)
t = []
for _ in range(200):
    t0 = time.perf_counter(); tflite_predict(x0); t.append(time.perf_counter() - t0)
quantized_time = np.mean(t) * 1000
quantized_size = len(quantized_tflite_model) / 1024
results.append({'Model': 'Quantized (INT8)', 'Accuracy': quantized_accuracy, 'Inference Time (ms)': quantized_time,
                'Size (KB)': quantized_size, 'Parameters': baseline_model.count_params()})
say(f"\nQuantized (INT8):\n  Accuracy: {quantized_accuracy:.4f}\n  Inference Time: {quantized_time:.3f} ms (TFLite interpreter)\n  Model Size: {quantized_size:.2f} KB (.tflite file)")

# ============================================================================ PART 5: comparison plots
results_df = pd.DataFrame(results)
baseline_size = results_df.loc[results_df['Model'] == 'Baseline (Cloud)', 'Size (KB)'].values[0]
results_df['Compression Ratio'] = baseline_size / results_df['Size (KB)']
say("\n" + results_df.round(4).to_string(index=False))

colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
ax = axes[0, 0]; bars = ax.bar(results_df['Model'], results_df['Accuracy'], color=colors)
ax.set_ylabel('Accuracy'); ax.set_title('Model Accuracy Comparison'); ax.set_ylim([0.8, 1.0]); ax.grid(True, alpha=0.3, axis='y')
for b in bars: ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=9)
ax = axes[0, 1]; bars = ax.bar(results_df['Model'], results_df['Size (KB)'], color=colors)
ax.set_ylabel('Size (KB)'); ax.set_title('Model Size Comparison'); ax.grid(True, alpha=0.3, axis='y')
for b in bars: ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{b.get_height():.1f}', ha='center', va='bottom', fontsize=9)
ax = axes[1, 0]; bars = ax.bar(results_df['Model'], results_df['Inference Time (ms)'], color=colors)
ax.set_ylabel('Inference Time (ms)'); ax.set_title('Single-sample Inference Time (CPU)'); ax.grid(True, alpha=0.3, axis='y')
for b in bars: ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{b.get_height():.2f}', ha='center', va='bottom', fontsize=9)
ax = axes[1, 1]; ax.scatter(results_df['Compression Ratio'], results_df['Accuracy'], s=200, alpha=0.6, c=colors)
for _, row in results_df.iterrows():
    ax.annotate(row['Model'], (row['Compression Ratio'], row['Accuracy']), xytext=(5, 5), textcoords='offset points', fontsize=8)
ax.set_xlabel('Compression Ratio (Higher is Better)'); ax.set_ylabel('Accuracy'); ax.set_title('Compression vs Accuracy Tradeoff'); ax.grid(True, alpha=0.3)
for a in axes.flat: plt.setp(a.xaxis.get_majorticklabels(), rotation=20, ha='right')
plt.tight_layout(); plt.savefig(fig_path('edge_model_comparison.png'), dpi=160); plt.close()
say("\nComparison visualization saved as 'edge_model_comparison.png'")

# ============================================================================ PART 6: recommendations
say("\n" + "=" * 70 + "\nEDGE DEPLOYMENT RECOMMENDATIONS\n" + "=" * 70)
recommendations = {
    'Microcontroller (MCU)': ('Quantized INT8', 'Minimal memory footprint, integer-only math, ultra-low power', 'Sensor nodes, wearables, battery-powered devices'),
    'Edge Gateway': ('Pruned or Distilled', 'Balance of accuracy and efficiency', 'Industrial IoT, smart city gateways, local processing'),
    'Edge Server': ('Baseline or Ensemble', 'Maximum accuracy, sufficient resources', 'Autonomous vehicles, robotics, critical applications'),
}
for device, (m, reason, use) in recommendations.items():
    say(f"\n{device}:\n  Recommended Model: {m}\n  Reason: {reason}\n  Use Cases: {use}")
say("\n" + "=" * 70 + "\nSIMULATION COMPLETE\n" + "=" * 70)
say(f"\nKey Takeaways:\n1. Quantization achieves {results_df.iloc[3]['Compression Ratio']:.1f}x compression with "
    f"{(baseline_accuracy - quantized_accuracy) * 100:+.2f} points of accuracy change")
say(f"2. The smaller 'pruned' architecture cuts parameters by {(1 - results_df.iloc[1]['Parameters'] / results_df.iloc[0]['Parameters']) * 100:.0f}%")
say(f"3. The distilled student has {results_df.iloc[2]['Parameters']:,} parameters ({results_df.iloc[2]['Compression Ratio']:.1f}x smaller) at {distilled_accuracy:.3f} accuracy")

# ============================================================================ REPORT
r = Report("Lab 5: Edge Computing Simulation with Lightweight Framework", date="November 2026")
r.h2("Objective")
r.p("Simulate deploying a machine-learning classifier on edge devices. Train a full-size model as if it lived in the cloud, then shrink "
    "it with three compression techniques and measure what each one costs in accuracy and what it saves in size and inference time. "
    "The GPU was disabled so everything runs on CPU, like a small edge box would.")
r.h2("What I did")
r.ul([
    "Dataset: 10,000 synthetic IoT sensor readings with 20 features and 3 device states (scikit-learn make_classification), 80/20 train/test split.",
    "Baseline cloud model: a 4-layer dense network (128-64-32-3 units, dropout 0.3) trained for 20 epochs.",
    "Pruned model: the same design with every hidden layer cut in half (64-32-3), which is what structured pruning does to a network.",
    "Quantized model: the baseline converted to TensorFlow Lite with full INT8 quantization using 100 representative samples, then run through the TFLite interpreter.",
    "Distilled model: a tiny 32-16-3 student trained with a custom loss that mixes the true labels with the teacher's softened predictions (temperature 3, alpha 0.5). "
    "I also trained the same tiny network without a teacher so I could see what distillation actually adds.",
    "Measured accuracy, parameter count, size (float32 bytes, or the real .tflite file size) and single-sample inference time over 200 runs.",
])
r.fig(fig_path('fig1_training.png'), "Figure 1. Training curves for the baseline model.")
r.h2("Results")
r.table(results_df[['Model', 'Accuracy', 'Parameters', 'Size (KB)', 'Compression Ratio', 'Inference Time (ms)']], floatfmt="{:.3f}")
r.p(f"For reference, the same 32-16-3 network trained on hard labels only (no teacher) scored {plain_small_accuracy:.3f}, versus "
    f"{distilled_accuracy:.3f} with distillation.")
r.fig(fig_path('edge_model_comparison.png'), "Figure 2. Accuracy, size, inference time and the compression-vs-accuracy trade-off.")
r.h2("Edge deployment recommendations")
r.table(pd.DataFrame([{'Device': d, 'Recommended model': m, 'Reason': rs, 'Use cases': u} for d, (m, rs, u) in recommendations.items()]))
r.h2("What I learned")
r.p(f"All four models land within a few points of each other on accuracy ({results_df['Accuracy'].min():.3f} to {results_df['Accuracy'].max():.3f}), "
    f"but they differ a lot in size. INT8 quantization is the best deal: the .tflite file is about {results_df.iloc[3]['Compression Ratio']:.1f}x smaller than "
    "the float32 weights (the .tflite file also carries metadata; the weights alone shrink 4x) and accuracy is essentially unchanged, so it is "
    "the first thing to try on a microcontroller. Shrinking the architecture (pruning) and distillation give even smaller models at a cost of "
    f"about {(baseline_accuracy - distilled_accuracy)*100:.1f} accuracy points. "
    + (f"Distillation helped: the same tiny network trained on hard labels alone reached {plain_small_accuracy:.3f}, versus {distilled_accuracy:.3f} with the teacher's soft labels. "
       if distilled_accuracy > plain_small_accuracy else
       f"In this run distillation did not beat plain training of the same tiny network ({plain_small_accuracy:.3f} vs {distilled_accuracy:.3f}); with only 3 classes and clean synthetic data the teacher's soft labels carry little extra information, so the benefit of distillation shows up more on harder, noisier problems. ")
    + "One surprise was inference time: for the three Keras models the time is dominated by Python and framework overhead, not by the math, so the "
    "smaller models are barely faster on a laptop CPU. The TFLite interpreter, with no Keras overhead and integer math, was about "
    f"{results_df.iloc[0]['Inference Time (ms)']/results_df.iloc[3]['Inference Time (ms)']:.0f}x faster per sample, which is the kind of gain an "
    "edge device would actually see. The original lab used an estimated 0.5 ms for the quantized model; I measured the real interpreter instead "
    "so the comparison is fair.")
r.h2("Program output")
r.pre(log.getvalue())
r.code_file(os.path.abspath(__file__), "Appendix: Python code")
r.save(fig_path('Lab5_Report.html'))
print("report written")
