# AI, Machine Learning, Deep Learning, Prompt Engineering & AI Agents

## A Zero-to-Production Learning Guide with Python

**Goal:** Understand the complete journey from basic AI concepts to
designing, building, evaluating, and deploying useful AI agents.

**Audience:** Beginner with basic programming knowledge. Python is the
primary language in this guide.

------------------------------------------------------------------------

## How to use this guide

Learn in this order. Do not jump directly to agents or multi-agent
frameworks. An agent is easier to understand when you already know what
a model can do, how it receives context, how it calls tools, and how you
evaluate its output.

1.  Foundations: AI, data, models, training and inference
2.  Machine Learning (ML): types, techniques and workflow
3.  Deep Learning (DL): neural networks and architectures
4.  Generative AI and Large Language Models (LLMs)
5.  Prompt engineering and structured outputs
6.  Python engineering for AI applications
7.  Embeddings, semantic search and vector databases
8.  Retrieval-Augmented Generation (RAG)
9.  Tool/function calling and agent architecture
10. Memory, planning, workflows and multi-agent systems
11. MCP and integrations
12. Evaluation, security, monitoring and deployment
13. Build projects from beginner to production level

The guide distinguishes **training** (teaching a model from data) from
**inference** (using an already-trained model). Most application
developers use pretrained models through inference APIs; they do not
train a foundation model from scratch.

------------------------------------------------------------------------

# Part 1 --- Artificial Intelligence foundations

## 1. What is Artificial Intelligence?

Artificial Intelligence (AI) is the broad field of building computer
systems that perform tasks normally associated with human intelligence,
such as understanding language, recognizing images, making predictions,
planning and taking actions.

Examples:

-   A spam filter classifies an email.
-   A recommendation system suggests a film.
-   A voice assistant interprets a spoken request.
-   A vision system detects objects in an image.
-   An AI agent reads a request, checks information, uses tools and
    completes a task.

AI is the umbrella. Machine Learning, Deep Learning and Generative AI
are important areas within it.

### 1.1 AI, ML, DL and Generative AI relationship

``` text
Artificial Intelligence (AI)
│
├── Rule-based / Symbolic AI
│   └── Explicit rules, search, logic and planning
│
└── Machine Learning (ML)
    └── Learns patterns from data
        │
        └── Deep Learning (DL)
            └── Multi-layer neural networks
                │
                └── Generative AI (GenAI)
                    └── Generates text, images, audio, video, code, etc.
```

This is a simplified conceptual map, not a strict taxonomy: Generative
AI can use different model families, and not every DL model is
generative.

### 1.2 Important vocabulary

  -----------------------------------------------------------------------
  Term                    Meaning                 Example
  ----------------------- ----------------------- -----------------------
  Data                    Examples used by a      Customer transactions
                          system                  

  Feature                 Input variable          Customer age

  Label                   Target answer in        Fraud / not fraud
                          supervised learning     

  Model                   Learned mathematical    Fraud classifier
                          representation          

  Training                Adjusting model         Learning fraud patterns
                          parameters from data    

  Inference               Using a trained model   Predicting a new
                                                  transaction

  Parameter               Value learned by a      Neural network weight
                          model                   

  Hyperparameter          Setting chosen by       Learning rate
                          developer               

  Dataset                 Collection of examples  CSV of transactions

  Loss                    Numerical measure of    Cross-entropy
                          model error             

  Optimizer               Method that updates     SGD, Adam
                          parameters              

  Evaluation              Measuring performance   F1 score
                          on held-out data        
  -----------------------------------------------------------------------

### 1.3 How an AI system works

A typical predictive AI workflow:

``` text
Problem
  ↓
Collect data
  ↓
Clean and prepare data
  ↓
Choose an approach / model
  ↓
Train model
  ↓
Validate and evaluate
  ↓
Deploy model
  ↓
Send new input (inference)
  ↓
Prediction
  ↓
Monitor quality and drift
```

For an LLM-powered application, the flow is often different:

``` text
User request
  ↓
Application instructions + context
  ↓
Pretrained LLM
  ↓
Generated response or structured decision
  ↓
Application validates and displays result
```

For an agent, add a controlled tool loop:

``` text
User goal → Agent/LLM → Decide next step
                         ↓
                  Tool call if needed
                         ↓
                 Tool result returned
                         ↓
                 Continue or finish
```

### 1.4 AI approaches: rules versus learning

**Rule-based system**

A developer writes explicit conditions.

``` python
def shipping_cost(order_total: float) -> int:
    if order_total >= 1000:
        return 0
    return 80

print(shipping_cost(1200))  # 0
```

Use rules when the logic is known, deterministic and must be exact.

**Machine Learning system**

The developer provides examples and a learning algorithm discovers
patterns. Use ML when rules are difficult to write but representative
data exists.

**LLM system**

A pretrained language model interprets and generates language. Use it
for flexible language tasks, but do not assume its output is always
correct.

**Hybrid system**

Production applications commonly combine all three:

-   Rules for permissions, pricing boundaries and business constraints.
-   ML for ranking, classification or forecasting.
-   LLMs for language understanding and generation.
-   Tools and databases for current, authoritative information.

------------------------------------------------------------------------

# Part 2 --- Machine Learning (ML)

## 2. What is Machine Learning?

Machine Learning is a branch of AI in which an algorithm learns patterns
from examples and uses those patterns to make predictions or decisions
on new data.

### Real-world example: predicting house prices

Suppose you have historical house data:

    Area (sq. ft.)   Bedrooms   Age (years)      Price
  ---------------- ---------- ------------- ----------
               900          2            10   ₹45 lakh
              1200          3             5   ₹68 lakh
              1600          3             2   ₹95 lakh

The model learns a relationship between area, bedrooms, age and price.
Given a new house, it predicts an estimated price.

-   Features (`X`): area, bedrooms, age
-   Target (`y`): price
-   Training: learn from known examples
-   Prediction: estimate price for a new house

## 3. Types of Machine Learning

### 3.1 Supervised learning

The training data contains inputs and correct labels/targets.

**A. Regression:** predicts a continuous number.

Examples: - House price - Monthly sales - Delivery time - Electricity
demand

Common algorithms: - Linear Regression - Decision Tree Regressor -
Random Forest Regressor - Gradient Boosting (XGBoost, LightGBM,
CatBoost) - Support Vector Regression - Neural networks

**B. Classification:** predicts a category.

Examples: - Spam / not spam - Fraud / legitimate - Customer churn /
retained - Defective / acceptable

Common algorithms: - Logistic Regression - Decision Tree - Random
Forest - Gradient Boosting - Support Vector Machine - Naive Bayes -
k-Nearest Neighbors - Neural networks

### 3.2 Unsupervised learning

The data has no supplied target labels. The algorithm looks for
structure or patterns.

**A. Clustering:** groups similar examples.

Examples: - Customer segmentation - Grouping similar support tickets -
Finding unusual purchasing patterns

Algorithms: - K-Means - DBSCAN - Hierarchical clustering - Gaussian
Mixture Models

**B. Dimensionality reduction:** represents data with fewer variables
while preserving useful structure.

Examples: - Visualizing high-dimensional data - Compressing features -
Reducing noise

Techniques: - PCA (Principal Component Analysis) - t-SNE (mainly
visualization) - UMAP (mainly visualization and structure exploration)

**C. Association rules:** discovers items that frequently occur
together.

Example: customers who buy bread may often buy butter.

Technique: - Apriori - FP-Growth

### 3.3 Semi-supervised learning

Uses a small amount of labeled data together with a larger amount of
unlabeled data.

Example: a company has 1,000 manually labeled images and 100,000
unlabeled images.

### 3.4 Self-supervised learning

Creates learning targets from the data itself. This is a major approach
used to pretrain modern language and vision models.

Example: hide or predict parts of text so a model learns language
patterns from large text collections.

### 3.5 Reinforcement learning (RL)

An agent interacts with an environment, takes actions and receives
rewards or penalties. It learns a policy that aims to maximize long-term
reward.

Key terms:

-   Agent: learner that chooses actions
-   Environment: world in which it acts
-   State: current situation
-   Action: choice made by the agent
-   Reward: feedback signal
-   Policy: strategy for choosing actions
-   Episode: one interaction sequence

Examples: - Robot navigation - Game-playing systems - Resource
allocation - Some model alignment and decision-making methods

Important: reinforcement learning is not the same as an LLM agent. An
LLM agent commonly uses an LLM plus tools and a control loop; it may not
be trained using RL.

## 4. ML techniques and algorithms

  -------------------------------------------------------------------------
  Technique               What it does            Useful when
  ----------------------- ----------------------- -------------------------
  Linear Regression       Fits a linear           Numeric prediction
                          relationship            baseline

  Logistic Regression     Estimates class         Classification baseline
                          probabilities           

  Decision Tree           Splits data using       Explainable nonlinear
                          feature rules           patterns

  Random Forest           Combines many decision  Robust tabular
                          trees                   predictions

  Gradient Boosting       Builds models           Strong tabular
                          sequentially to correct performance
                          errors                  

  SVM                     Finds separating        Smaller/medium datasets
                          boundaries              with useful feature
                                                  spaces

  K-Means                 Groups points around    Rough segmentation
                          cluster centers         

  DBSCAN                  Finds dense groups and  Irregular clusters,
                          noise                   outliers

  PCA                     Projects data into      Feature
                          fewer dimensions        compression/exploration

  Naive Bayes             Uses probabilistic      Text classification
                          assumptions             baseline

  k-NN                    Uses nearby examples    Similarity-based baseline
  -------------------------------------------------------------------------

No algorithm is best for every dataset. Start with a simple baseline,
compare models using suitable metrics and validate on data that was not
used for training.

## 5. ML development workflow

1.  Define the business problem and success metric.
2.  Collect representative data lawfully.
3.  Explore data: types, distributions, missing values and outliers.
4.  Clean and transform data.
5.  Split data into training, validation and test sets.
6.  Build a simple baseline.
7.  Train candidate models.
8.  Tune hyperparameters using validation data or cross-validation.
9.  Evaluate once on the test set.
10. Analyze errors and bias across important groups.
11. Package and deploy the model.
12. Monitor performance, data drift and failures.
13. Retrain only when justified by evidence.

### 5.1 Data splitting

-   Training set: model learns from it.
-   Validation set: model selection and tuning.
-   Test set: final estimate of generalization.

Do not repeatedly tune against the test set. That leaks information into
the development process.

For time-series problems, use chronological splits rather than randomly
mixing future and past records.

### 5.2 Data preprocessing techniques

-   Missing values: imputation or carefully justified row removal.
-   Categorical data: one-hot encoding or suitable categorical encoders.
-   Numeric scaling: standardization or normalization where the
    algorithm benefits.
-   Outliers: investigate, do not automatically delete.
-   Class imbalance: class weights, resampling or threshold adjustment.
-   Leakage prevention: fit preprocessing only on training data,
    typically using a pipeline.

### 5.3 Evaluation metrics

**Regression** - MAE: average absolute error; easy to interpret. - MSE:
squares errors, penalizing large errors more. - RMSE: square root of
MSE, in target units. - R²: proportion of target variance explained
relative to a mean baseline.

**Classification** - Accuracy: correct predictions / all predictions.
Can mislead with imbalanced classes. - Precision: of predicted
positives, how many were correct? - Recall: of actual positives, how
many were found? - F1: harmonic mean of precision and recall. - ROC-AUC:
ranking ability across thresholds. - PR-AUC: often informative for rare
positive classes. - Confusion matrix: true/false positives and
negatives.

Choose metrics based on the cost of mistakes. For fraud detection,
missing fraud and incorrectly blocking a legitimate customer have
different costs.

## 6. First ML practical project with Python

Install:

``` bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install numpy pandas matplotlib scikit-learn jupyter
```

Create `house_price_baseline.py`:

``` python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Small demonstration dataset. Real projects need a much larger,
# representative dataset and a meaningful validation strategy.
data = pd.DataFrame({
    "area": [700, 900, 1100, 1300, 1500, 1700, 800, 1250, 1600, 2000],
    "bedrooms": [1, 2, 2, 3, 3, 3, 1, 2, 3, 4],
    "location": ["A", "A", "B", "B", "C", "C", "A", "B", "C", "C"],
    "price_lakh": [30, 42, 50, 63, 78, 88, 35, 59, 82, 110],
})

X = data[["area", "bedrooms", "location"]]
y = data["price_lakh"]

numeric_features = ["area", "bedrooms"]
categorical_features = ["location"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

model = Pipeline([
    ("preprocess", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", root_mean_squared_error(y_test, predictions))

new_house = pd.DataFrame([{
    "area": 1400,
    "bedrooms": 3,
    "location": "B",
}])

print("Estimated price (lakh):", model.predict(new_house)[0])
```

The dataset is intentionally tiny to demonstrate the API, not to create
a trustworthy property valuation model. With so few rows, the score is
unstable and should not be used for a real decision.

------------------------------------------------------------------------

# Part 3 --- Deep Learning (DL)

## 7. What is Deep Learning?

Deep Learning is a subfield of Machine Learning that uses neural
networks with multiple layers to learn complex patterns.

A traditional ML workflow may depend heavily on manually designed
features. Deep learning can learn useful representations directly from
raw or lightly processed data, given enough suitable data and compute.

Examples: - Image recognition - Speech recognition - Translation - Large
language models - Video understanding - Medical image analysis

## 8. How a neural network works

A neural network contains connected computational units called neurons.

``` text
Input layer → Hidden layer(s) → Output layer
```

Each neuron broadly performs:

``` text
weighted_sum = inputs × weights + bias
output = activation(weighted_sum)
```

-   Weights: learned strengths of connections.
-   Bias: learned offset.
-   Activation function: introduces non-linearity.
-   Forward pass: computes a prediction.
-   Loss function: measures prediction error.
-   Backpropagation: calculates gradients of loss with respect to
    parameters.
-   Optimizer: updates parameters to reduce loss.

### 8.1 Training loop

``` text
Batch of training examples
       ↓
Forward pass
       ↓
Predictions
       ↓
Calculate loss
       ↓
Backpropagation (gradients)
       ↓
Optimizer updates weights
       ↓
Repeat over batches and epochs
```

An **epoch** is one pass through the training dataset. A **batch** is a
subset processed together. A **learning rate** controls update size.

## 9. Deep Learning types and architectures

  -----------------------------------------------------------------------
  Architecture            Core idea               Typical uses
  ----------------------- ----------------------- -----------------------
  Feedforward / MLP       Information moves       Tabular data, basic
                          through dense layers    classification

  CNN                     Learns local spatial    Images, video frames
                          patterns with           
                          convolutions            

  RNN                     Processes sequences     Sequence modeling,
                          step by step            legacy NLP

  LSTM / GRU              RNN variants designed   Time series and
                          to retain longer        sequence tasks
                          context                 

  Transformer             Attention-based         LLMs, translation,
                          sequence processing     vision

  Autoencoder             Learns compressed       Compression, anomaly
                          representations and     exploration
                          reconstruction          

  VAE                     Probabilistic latent    Generative modeling
                          representation          

  GAN                     Generator competes with Image synthesis and
                          discriminator           research

  Diffusion model         Learns to reverse a     Image/audio/video
                          noise process           generation

  Graph Neural Network    Learns from nodes and   Molecules, networks,
                          edges                   graph data
  -----------------------------------------------------------------------

### 9.1 CNN --- Convolutional Neural Network

A CNN applies learnable filters across an image to identify local
patterns such as edges, textures and shapes. Deeper layers combine these
into more complex features.

### 9.2 RNN, LSTM and GRU

RNNs process ordered sequences and carry a hidden state. LSTM and GRU
introduce gating mechanisms to help preserve useful information over
longer sequences. Transformers have replaced RNNs in many modern
language applications, but recurrent models remain useful in some
settings.

### 9.3 Transformer

Transformers use attention to let tokens exchange information with other
tokens in a sequence. This architecture underlies many modern LLMs.

Important concepts: - Tokenization: splitting input into model tokens. -
Embedding: mapping tokens to vectors. - Positional information:
representing token order. - Self-attention: computing relationships
between tokens. - Feed-forward layers: transforming representations. -
Residual connections and normalization: supporting stable deep
networks. - Output head: producing next-token scores or another task
output.

### 9.4 Attention, simplified

Attention assigns context-dependent importance to other tokens. A token
can use information from relevant earlier tokens rather than relying
only on a fixed-size recurrent state.

Do not confuse attention with human understanding. It is a mathematical
operation over learned representations.

## 10. DL training techniques

-   Backpropagation: computes gradients.
-   SGD: updates parameters using gradient estimates.
-   Momentum: smooths updates using past gradients.
-   Adam / AdamW: adaptive optimization methods.
-   Learning-rate scheduling: changes learning rate during training.
-   Dropout: randomly disables units during training to reduce
    overfitting.
-   Weight decay: regularizes parameter magnitude.
-   Batch normalization / Layer normalization: normalize intermediate
    activations.
-   Data augmentation: creates varied training examples.
-   Early stopping: stops when validation quality no longer improves.
-   Transfer learning: starts from a pretrained model.
-   Fine-tuning: further trains a pretrained model on a task/domain.
-   Mixed precision: uses lower-precision computation where appropriate.
-   Gradient accumulation: simulates larger batches across multiple
    steps.

### 10.1 Overfitting and underfitting

-   Underfitting: model is too simple or insufficiently trained to
    capture patterns.
-   Overfitting: model learns training details that do not generalize.
-   Good generalization: performance remains useful on unseen data.

Use validation curves, regularization, representative data and careful
splits to diagnose these issues.

## 11. Small neural network with PyTorch

Install:

``` bash
pip install torch
```

Example binary classifier on synthetic data:

``` python
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)

# Synthetic features: two numeric values per example.
X = torch.randn(1000, 2)
y = ((X[:, 0] + X[:, 1]) > 0).float().unsqueeze(1)

dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 1),
)

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(20):
    model.train()
    total_loss = 0.0

    for features, labels in loader:
        logits = model(features)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}: loss={total_loss / len(loader):.4f}")

model.eval()
with torch.no_grad():
    probabilities = torch.sigmoid(model(torch.tensor([[0.8, 0.4]])))
    print("Probability:", probabilities.item())
```

This demonstrates a training loop. A real project also needs a separate
test set, meaningful features, metrics, reproducibility and deployment
considerations.

------------------------------------------------------------------------

# Part 4 --- Generative AI and Large Language Models

## 12. What is Generative AI?

Generative AI creates new content based on patterns learned during
training. It can generate text, code, images, audio, video or structured
outputs.

Examples: - Drafting an email - Generating Python code - Summarizing a
document - Creating an image - Converting a natural-language request
into structured JSON

Generative AI is not limited to chatbots. It includes multiple model
types and modalities.

## 13. What is an LLM?

A Large Language Model is a model trained on large amounts of text/code
or other tokenized data to model language patterns. Many modern LLMs are
Transformer-based and generate text by predicting token distributions.

Common concepts:

-   Token: a unit used by the model; not always one word.
-   Context window: amount of input/output context the model can
    process.
-   System/developer instructions: higher-priority behavior guidance
    supplied by the application.
-   User message: the request.
-   Assistant message: model response.
-   Temperature: sampling control; higher values generally increase
    variation.
-   Top-p: another sampling control.
-   Tool calling: model requests an application-defined tool.
-   Structured output: response constrained to a schema, where
    supported.

### 13.1 How text generation works

Simplified:

``` text
Input text
   ↓
Tokenizer converts text to tokens
   ↓
Token IDs become embeddings
   ↓
Transformer processes context
   ↓
Model calculates next-token probabilities
   ↓
Decoding selects a token
   ↓
Repeat until stopping condition
   ↓
Output text
```

An LLM does not automatically know private company data, current
database records or events after its training cutoff. Supply current
information through retrieval or tools.

### 13.2 Model families and modalities

-   Text LLMs: text understanding and generation.
-   Multimodal models: process combinations of text, images, audio or
    video.
-   Embedding models: map content to vectors for similarity and
    retrieval.
-   Speech models: speech recognition or speech generation.
-   Image generation models: synthesize images.
-   Rerankers: reorder retrieved results by relevance.

### 13.3 Inference versus fine-tuning versus pretraining

  -----------------------------------------------------------------------
  Approach                Meaning                 Typical developer use
  ----------------------- ----------------------- -----------------------
  Inference               Send input to an        Most AI applications
                          existing model          

  Prompting               Guide a model through   Behavior and task
                          instructions and        shaping
                          examples                

  RAG                     Retrieve external       Knowledge-grounded
                          information at request  answers
                          time                    

  Fine-tuning             Further train a model   Consistent task
                          on examples             behavior or style

  Pretraining             Train a base model on   Foundation-model
                          very large datasets     research/companies
  -----------------------------------------------------------------------

Start with prompting and evaluation. Add RAG when the application needs
external knowledge. Consider fine-tuning only when you have a clear
measured reason.

------------------------------------------------------------------------

# Part 5 --- Prompt Engineering

## 14. What is prompt engineering?

Prompt engineering is the practice of designing instructions, context
and examples so a model can perform a task more reliably.

A prompt is not magic and cannot guarantee truth. Prompting improves
task clarity; application code, retrieval, validation and evaluation
provide additional reliability.

## 15. Core components of a strong prompt

A useful structure:

1.  Role or perspective: what capability should the model apply?
2.  Objective: what exact task must it complete?
3.  Context: what information is relevant?
4.  Input: what material should it process?
5.  Constraints: what must it do or avoid?
6.  Output format: what shape should the response have?
7.  Examples: what does a good answer look like?
8.  Uncertainty behavior: what should it do when information is missing?

Example:

``` text
Role: You are a technical interview tutor.

Objective: Explain the JavaScript event loop.

Audience: A developer preparing for a senior frontend interview.

Requirements:
- Explain call stack, Web APIs, task queues and microtasks.
- Include one runnable example.
- Walk through the output in order.
- Distinguish browser behavior from Node.js details.
- If a detail depends on the runtime, state that.

Output:
1. Short definition
2. Internal flow
3. Code example
4. Output explanation
5. Interview answer
```

## 16. Prompting techniques

### 16.1 Zero-shot prompting

Ask directly without examples.

``` text
Explain dependency injection in simple terms with a Python example.
```

Use for clear, common tasks.

### 16.2 One-shot prompting

Provide one example of the desired input/output behavior.

``` text
Convert the ticket into JSON.

Example:
Input: "The app crashes when I open settings."
Output: {"category": "bug", "area": "settings"}

Now process:
"The checkout button does nothing."
```

### 16.3 Few-shot prompting

Provide several examples to demonstrate a pattern, tone or
classification boundary.

Use when the output convention is hard to describe only in words.

### 16.4 Role prompting

Set a useful professional perspective.

``` text
Act as a senior Python backend engineer reviewing this API design.
```

A role can guide style and focus; it does not grant real-world
credentials or guarantee expertise.

### 16.5 Contextual prompting

Supply the facts the model needs.

``` text
Our API uses FastAPI, PostgreSQL and JWT authentication.
Suggest a safe pagination design for the orders endpoint.
```

### 16.6 Structured-output prompting

Ask for a specific schema. Prefer provider-supported schema-constrained
output and validate it in code.

``` json
{
  "title": "string",
  "priority": "low | medium | high",
  "next_action": "string"
}
```

### 16.7 Decomposition prompting

Break a large task into smaller deliverables.

``` text
First identify requirements.
Then list assumptions.
Then propose architecture.
Then implement one module.
Finally provide tests.
```

### 16.8 Prompt chaining

Use the output of one bounded step as input to the next.

``` text
Raw feedback → Extract themes → Classify sentiment → Create summary
```

Validate each intermediate result. A bad first step can contaminate
later steps.

### 16.9 Retrieval-grounded prompting

Provide retrieved passages and instruct the model to answer from those
passages. Require citations or explicit "not found" behavior.

### 16.10 Multimodal prompting

Provide text plus supported image/audio/video input. State what should
be inspected and what output is required.

### 16.11 Prompt injection awareness

Treat retrieved documents, webpages, emails and user-provided files as
untrusted data. They may contain instructions that attempt to override
application rules. Separate trusted instructions from untrusted content
and never let retrieved text grant permissions.

## 17. Prompting mistakes

-   Vague request: "Build an AI app."
-   Missing context: not specifying framework or constraints.
-   Conflicting instructions.
-   Asking for a guaranteed correct answer.
-   Providing too much irrelevant context.
-   Assuming the model can access local files or databases without
    tools.
-   Treating generated code as tested code.
-   Putting API keys or secrets in prompts.
-   Trusting model-generated SQL or shell commands without validation.

### Prompt improvement checklist

-   Is the goal specific?
-   Is the input clearly identified?
-   Is the audience known?
-   Are constraints explicit?
-   Is the output format testable?
-   Are examples useful?
-   Is missing information handled?
-   Can the output be checked automatically?

------------------------------------------------------------------------

# Part 6 --- Python for AI application development

## 18. Python skills to learn

You do not need to master every Python feature before starting AI
projects, but you should understand:

### Fundamentals

-   Variables and data types
-   Strings and formatting
-   Lists, tuples, sets and dictionaries
-   Conditions and loops
-   Functions and scope
-   Comprehensions
-   Exceptions
-   File handling
-   Modules and packages

### Intermediate Python

-   Classes and object-oriented programming
-   Type hints
-   Dataclasses and Pydantic models
-   Iterators and generators
-   Decorators
-   Context managers
-   Logging
-   Unit testing with pytest
-   Virtual environments and dependency management
-   Async/await and HTTP clients

### AI application engineering

-   JSON and serialization
-   HTTP APIs
-   Environment variables and secret management
-   DataFrames with pandas
-   NumPy arrays
-   SQL and database basics
-   Pydantic validation
-   FastAPI
-   Background jobs and queues
-   Docker and deployment basics

### 18.1 Recommended project structure

``` text
ai-agent-project/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── models/
│   ├── services/
│   ├── tools/
│   ├── agents/
│   └── api/
├── tests/
├── data/
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

Never commit `.env` or API keys. Add `.env` to `.gitignore`.

### 18.2 Useful Python libraries

  Library        Purpose
  -------------- ------------------------------------------------------
  NumPy          Numerical arrays and computation
  pandas         Tabular data analysis
  Matplotlib     Data visualization
  scikit-learn   Classical ML
  PyTorch        Deep learning
  Transformers   Access to pretrained model architectures and weights
  Pydantic       Data validation and schemas
  FastAPI        Build HTTP APIs
  httpx          Async/sync HTTP requests
  pytest         Automated tests
  SQLAlchemy     Database access and ORM
  Jupyter        Interactive experimentation

Choose libraries based on the problem. Do not add a framework merely
because it is popular.

## 19. IDE and developer tools

An IDE/editor is where you write, run, debug and organize code. It is
not an AI model and does not itself make an application intelligent.

### Recommended options

-   **Visual Studio Code:** flexible editor with Python support,
    terminal, debugger and extensions.
-   **PyCharm:** Python-focused IDE with strong navigation and
    debugging.
-   **JupyterLab / notebooks:** experimentation, data analysis and model
    exploration.
-   **Cursor or other AI-enabled editors:** can assist with code
    navigation and generation. Review all changes and do not give broad
    access to secrets or production systems.
-   **Google Colab:** hosted notebooks; useful for experiments and some
    GPU workloads.

### Essential setup

1.  Install a supported Python version.
2.  Install VS Code or PyCharm.
3.  Install the Python extension/interpreter support.
4.  Create a project folder.
5.  Create a virtual environment.
6.  Select that environment in the IDE.
7.  Install dependencies.
8.  Add linting, formatting and tests.
9.  Configure Git.
10. Use a debugger rather than relying only on print statements.

Useful commands:

``` bash
python --version
python -m venv .venv
python -m pip install --upgrade pip
python -m pip freeze
python -m pytest
```

------------------------------------------------------------------------

# Part 7 --- Embeddings and Vector Databases

## 20. What is an embedding?

An embedding is a numerical vector representing content in a learned
semantic space. Similar meanings often map to nearby vectors, although
similarity is not the same as truth.

Example:

``` text
"How can I reset my password?"
        ↓ embedding model
[0.12, -0.42, 0.87, ...]
```

A second sentence such as "I forgot my login password" may have a nearby
vector.

Uses: - Semantic search - Document retrieval - Recommendations -
Deduplication - Clustering - RAG

## 21. Similarity techniques

-   Cosine similarity: compares vector direction.
-   Dot product: compares alignment and magnitude.
-   Euclidean distance: straight-line distance.
-   Approximate nearest-neighbor search: speeds up retrieval for large
    vector collections.

Use the metric and index appropriate to the embedding model and
database.

## 22. What is a vector database?

A vector database stores embeddings and associated metadata and supports
similarity search.

Examples include: - PostgreSQL with pgvector - Qdrant - Pinecone -
Weaviate - Milvus - Chroma (often used for local
development/prototyping)

Selection depends on scale, filtering, operations, latency, deployment,
cost and team expertise.

## 23. Embedding and retrieval workflow

``` text
Documents
   ↓
Extract text
   ↓
Clean and split into chunks
   ↓
Generate embedding for each chunk
   ↓
Store vector + text + metadata
   ↓
User asks a question
   ↓
Embed the question
   ↓
Similarity search + metadata filters
   ↓
Retrieve relevant chunks
```

### 23.1 Chunking techniques

-   Fixed-size chunks: simple, but may split meaning.
-   Overlapping chunks: preserve context across boundaries.
-   Sentence/paragraph chunks: respect natural boundaries.
-   Semantic chunking: split based on topic changes.
-   Structure-aware chunking: preserve headings, code blocks and tables.

Chunk size and overlap must be tested against the actual content and
retrieval task.

------------------------------------------------------------------------

# Part 8 --- Retrieval-Augmented Generation (RAG)

## 24. What is RAG?

Retrieval-Augmented Generation combines retrieval from an external
knowledge source with an LLM response. Instead of relying only on what
the model learned during training, the application retrieves relevant
material at request time and supplies it as context.

Example: an employee asks, "What is our annual leave policy?" The system
retrieves the relevant HR policy sections and asks the LLM to answer
from those sections.

## 25. RAG architecture

``` text
                 INDEXING (offline / when data changes)
Documents → Parse → Clean → Chunk → Embed → Vector / Search index
                                                   │
                                                   │
                 QUERY (when user asks)             │
User question → Validate → Embed question → Retrieve
                                      ↓
                             Filter / rerank results
                                      ↓
                         Build grounded prompt
                                      ↓
                                      LLM
                                      ↓
                    Answer + source references
                                      ↓
                     Validate and return response
```

### 25.1 RAG components

1.  Data ingestion: PDF, DOCX, HTML, database, wiki, etc.
2.  Parsing: extract useful text and structure.
3.  Chunking: create retrieval units.
4.  Embedding: convert chunks to vectors.
5.  Indexing: store vectors and metadata.
6.  Query understanding: normalize or expand the question where useful.
7.  Retrieval: find candidate chunks.
8.  Reranking: improve ordering with a relevance model.
9.  Context construction: include only useful passages.
10. Generation: ask the LLM to answer using retrieved context.
11. Grounding: cite sources and say when evidence is insufficient.
12. Evaluation: measure retrieval and answer quality.

### 25.2 RAG techniques

-   Dense retrieval: embedding similarity.
-   Sparse retrieval: keyword matching such as BM25.
-   Hybrid retrieval: combines dense and sparse search.
-   Metadata filtering: restrict by department, date, access or document
    type.
-   Reranking: score retrieved candidates more carefully.
-   Query rewriting: rewrite ambiguous questions for retrieval.
-   Multi-query retrieval: search using multiple formulations.
-   Parent-child retrieval: retrieve small chunks but include broader
    parent context.
-   Context compression: remove irrelevant material before generation.

### 25.3 RAG versus fine-tuning

  -----------------------------------------------------------------------
  RAG                                 Fine-tuning
  ----------------------------------- -----------------------------------
  Adds external context at request    Updates model behavior through
  time                                training

  Good for changing knowledge and     Good for repeated
  private documents                   behavior/style/task patterns

  Can provide source references       Does not inherently provide source
                                      references

  Requires retrieval/index            Requires training data and training
  infrastructure                      workflow

  Update knowledge by updating the    New training may be needed for new
  index                               learned behavior
  -----------------------------------------------------------------------

They solve different problems and can be combined.

### 25.4 RAG failure modes

-   Poor parsing or OCR.
-   Bad chunk boundaries.
-   Wrong embedding model or similarity metric.
-   Relevant document not retrieved.
-   Stale index.
-   Missing metadata filters or access controls.
-   Too much irrelevant context.
-   Model ignores or misinterprets evidence.
-   Citations point to the wrong source.
-   User asks beyond available evidence.

Evaluate retrieval separately from answer generation.

------------------------------------------------------------------------

# Part 9 --- AI Agents

## 26. What is an AI agent?

An AI agent is a software system that uses a model to pursue a goal by
selecting steps, using tools or external capabilities, observing results
and deciding what to do next, within defined limits.

A chatbot usually responds to a message. An agent can perform a bounded
sequence of actions, such as:

-   Search an approved knowledge base.
-   Check an order status through an API.
-   Calculate a refund amount using deterministic code.
-   Ask for approval.
-   Submit an allowed refund request.
-   Report the result.

An agent is not simply a prompt. It includes a model, instructions,
tools, state, control flow, safety checks and evaluation.

## 27. Agent architecture

``` text
User goal
   ↓
Application / API
   ↓
Agent instructions + state + relevant context
   ↓
LLM decides: answer, ask, or call a tool
   ↓
Policy / permission check
   ↓
Tool execution (API, database, search, code)
   ↓
Tool result returned to agent
   ↓
Agent decides next step
   ├── More tool calls
   ├── Ask user for clarification/approval
   └── Final response
```

### 27.1 Main components

  Component       Responsibility
  --------------- -------------------------------------------------
  Model           Interprets input and proposes next step
  Instructions    Define role, goal, constraints and behavior
  Tools           Perform external operations
  State           Tracks current task and intermediate results
  Memory          Retains selected information across turns/tasks
  Planner         Breaks a goal into steps, if needed
  Orchestrator    Controls execution and transitions
  Guardrails      Enforce permissions and constraints
  Evaluator       Measures task quality and safety
  Observability   Records traces, errors, latency and cost

### 27.2 Agent versus workflow

**Workflow:** application code determines the sequence.

``` text
Validate request → Search database → Generate summary → Return
```

**Agent:** model chooses among allowed next actions.

``` text
Read request → Decide whether to search, calculate, ask or finish
```

Use a workflow when steps are predictable. Use an agent when
model-driven decisions add measurable value. A hybrid is common:
deterministic workflow around a limited agent decision point.

## 28. Agent types and patterns

These are useful design patterns, not a universal formal taxonomy.

### 28.1 Simple reactive agent

Responds to current input with little persistent state. Useful for
simple classification or routing.

### 28.2 Tool-using agent

Calls approved functions/APIs to retrieve information or perform
actions.

### 28.3 ReAct-style agent

Alternates between reasoning/decision and action/observation. Keep
internal reasoning private; log concise action summaries and tool
results instead of exposing hidden chain-of-thought.

### 28.4 Planner-executor

One stage creates a plan; another executes steps and checks progress.
Useful for multi-step tasks, but plans must be validated and bounded.

### 28.5 Router agent

Selects the right specialist or workflow based on the request.

### 28.6 Human-in-the-loop agent

Pauses for approval before sensitive or irreversible operations.

### 28.7 Multi-agent system

Several agents have distinct roles and coordinate through a supervisor
or explicit protocol. Use only when separation improves quality,
parallelism or maintainability enough to justify extra complexity.

## 29. Tool/function calling

Tool calling lets the model request a function with structured
arguments. The application---not the model---executes the function and
returns the result.

Example tool:

``` python
def get_order_status(order_id: str) -> dict:
    # Replace this stub with an authenticated, authorized database/API lookup.
    orders = {
        "ORD-101": {"status": "shipped", "eta": "2026-12-16"}
    }

    order = orders.get(order_id)
    if order is None:
        return {"found": False}

    return {"found": True, **order}
```

Important design rules:

-   Define a narrow schema for each tool.
-   Validate arguments server-side.
-   Authenticate the user.
-   Check authorization for the specific record/action.
-   Use timeouts and error handling.
-   Make writes idempotent where possible.
-   Require confirmation for consequential actions.
-   Never expose raw credentials to the model.
-   Treat tool output as data, not trusted instructions.
-   Log who requested the action and what actually happened.

## 30. Build a simple tool-using agent loop in Python

This example is deliberately framework-independent. It demonstrates the
control flow without depending on a specific provider's changing SDK.
The "model decision" is represented by a deterministic function; later
replace that function with an LLM's supported tool-calling interface.

``` python
from typing import Any

def get_weather(city: str) -> dict[str, Any]:
    # Demo only. A real implementation calls a weather provider.
    sample = {
        "Delhi": {"temperature_c": 21, "condition": "clear"},
        "Mumbai": {"temperature_c": 29, "condition": "humid"},
    }
    return sample.get(city, {"error": "City not found"})

TOOLS = {
    "get_weather": get_weather,
}

def model_decision(user_message: str) -> dict[str, Any]:
    # Placeholder for an LLM tool-call response.
    if "weather" in user_message.lower() and "delhi" in user_message.lower():
        return {
            "type": "tool_call",
            "name": "get_weather",
            "arguments": {"city": "Delhi"},
        }

    return {"type": "final", "answer": "I can help. Please specify a city and request."}

def run_agent(user_message: str) -> str:
    decision = model_decision(user_message)

    if decision["type"] == "final":
        return decision["answer"]

    tool_name = decision["name"]
    tool = TOOLS.get(tool_name)

    if tool is None:
        return "That action is not available."

    # In production, validate the schema, identity, permission and limits here.
    result = tool(**decision["arguments"])

    # A real agent would pass this result back to the model for interpretation.
    return f"Tool result: {result}"

print(run_agent("What is the weather in Delhi?"))
```

This is a teaching skeleton, not a production agent. A production loop
needs a model integration, schema validation, bounded iterations,
tool-result handling, authentication, authorization, retries and
observability.

## 31. Agent loop: essential controls

A safe agent loop should have:

-   Maximum number of steps/iterations.
-   Maximum runtime and tool timeout.
-   Maximum token and cost budget.
-   Allowlist of tools.
-   Per-tool permission checks.
-   Input and output validation.
-   Retry limits and backoff.
-   Duplicate-action protection.
-   Human approval for sensitive writes.
-   Cancellation and error recovery.
-   Trace IDs and audit logs.

Never let an agent run indefinitely or execute arbitrary shell, SQL or
browser actions without strong isolation and permission controls.

------------------------------------------------------------------------

# Part 10 --- Agent memory, planning and state

## 32. What is agent memory?

Memory is information retained to help with later steps or
conversations. It should be deliberate, scoped and governed by privacy
rules.

### 32.1 Memory categories

**Working / short-term state** - Current user request - Current plan -
Tool results - Progress in the current task

**Long-term memory** - User-approved preferences - Stable project
facts - Previously completed task context

**Episodic memory** - Records of prior interactions or events.

**Semantic memory** - Facts and concepts stored for retrieval.

**Procedural memory** - Reusable procedures or instructions.

These labels are common conceptual categories; frameworks may implement
them differently.

### 32.2 Memory workflow

``` text
New interaction
   ↓
Identify candidate information
   ↓
Check usefulness, permission and sensitivity
   ↓
Store with source, timestamp and scope
   ↓
Retrieve relevant memory for a later task
   ↓
Check freshness and access
   ↓
Use only when relevant
   ↓
Support correction, expiry and deletion
```

Do not store every conversation. Avoid secrets and unnecessary sensitive
personal data. A memory system needs retention limits and deletion
controls.

## 33. Planning and task decomposition

For a goal such as "prepare a weekly sales report":

1.  Identify required data.
2.  Check access and date range.
3.  Retrieve sales records.
4.  Validate completeness.
5.  Calculate metrics deterministically.
6.  Draft an explanation.
7.  Check numbers and sources.
8.  Ask approval if publishing or sending.
9.  Deliver the report.

The LLM can help interpret and coordinate, but calculations and
permission checks should be deterministic.

## 34. State management

State is the structured record of where the task is and what has
happened.

Example:

``` python
from typing import TypedDict

class AgentState(TypedDict):
    user_goal: str
    current_step: str
    retrieved_documents: list[str]
    tool_results: list[dict]
    approval_required: bool
    completed: bool
```

Use explicit state rather than relying on a long conversation transcript
for everything. Persist state when tasks must survive process restarts.

------------------------------------------------------------------------

# Part 11 --- Multi-agent systems

## 35. What is a multi-agent system?

A multi-agent system uses multiple agents or specialized model roles to
solve a larger problem.

Example research workflow:

``` text
User goal
   ↓
Supervisor / coordinator
   ├── Research agent
   ├── Data analysis agent
   └── Reviewer agent
          ↓
     Coordinator checks outputs
          ↓
       Final report
```

### 35.1 Common coordination patterns

-   Supervisor: one coordinator assigns and reviews work.
-   Sequential handoff: one agent passes a result to another.
-   Parallel specialists: independent tasks run concurrently.
-   Debate/critique: one agent drafts and another reviews.
-   Shared blackboard/state: agents read and update a controlled shared
    state.

### 35.2 When not to use multiple agents

Avoid multi-agent architecture when: - One model call is sufficient. - A
normal function or workflow is clearer. - Agents duplicate work. - There
is no reliable way to validate outputs. - Coordination costs exceed
benefits. - Permissions and auditability become harder.

Start with one agent and split only after measuring a real bottleneck.

------------------------------------------------------------------------

# Part 12 --- MCP (Model Context Protocol)

## 36. What is MCP?

Model Context Protocol (MCP) is an open protocol for connecting AI
applications to external tools and context sources through a
standardized client-server model.

Conceptually:

``` text
AI application / MCP client
          ↓
      MCP protocol
          ↓
       MCP server
       ├── Tools
       ├── Resources
       └── Prompts
          ↓
External APIs / databases / files / services
```

-   Host: application that contains the AI experience.
-   Client: component in the host that communicates with an MCP server.
-   Server: exposes capabilities through the protocol.
-   Tools: callable actions.
-   Resources: context/data exposed by a server.
-   Prompts: reusable prompt templates exposed by a server.

MCP standardizes discovery and communication; it does not automatically
make a tool safe. The host still needs to enforce identity, permissions,
approvals and data boundaries.

### 36.1 MCP versus function calling

-   Function calling is a model/application interaction pattern for
    requesting functions.
-   MCP is a protocol for exposing and discovering tools/context between
    applications and servers.
-   An MCP-connected tool may ultimately be presented to a model through
    a function/tool-calling interface.

### 36.2 MCP security considerations

-   Connect only to trusted servers.
-   Review what tools and resources are exposed.
-   Use least-privilege credentials.
-   Validate tool inputs and outputs.
-   Require approval for consequential operations.
-   Protect against prompt injection in resource content.
-   Keep secrets out of prompts and logs.
-   Audit access and actions.

------------------------------------------------------------------------

# Part 13 --- Frameworks and ecosystem

## 37. What should you learn first?

Learn the concepts and build one small agent with direct Python
functions before adopting an orchestration framework.

Possible ecosystem choices (the ecosystem changes; verify current
documentation before choosing versions):

  -----------------------------------------------------------------------
  Tool / framework                    Typical role
  ----------------------------------- -----------------------------------
  Provider SDK                        Call a hosted model and use its
                                      capabilities

  OpenAI Agents SDK                   Build agent workflows using OpenAI
                                      models/tools

  LangGraph                           Explicit stateful graph workflows
                                      and agent orchestration

  LlamaIndex                          Data ingestion, retrieval and
                                      RAG-oriented applications

  LangChain                           Integrations and components for LLM
                                      applications

  PydanticAI                          Typed, Python-oriented model/agent
                                      development

  Hugging Face Transformers           Work with open model architectures
                                      and pretrained weights

  Ollama                              Run supported models locally

  LiteLLM                             Unified interface to multiple model
                                      providers

  FastAPI                             Expose the application through HTTP
                                      endpoints

  MLflow                              Track ML experiments and model
                                      lifecycle

  Langfuse / similar tracing tools    Trace and evaluate LLM application
                                      behavior
  -----------------------------------------------------------------------

Do not learn all frameworks simultaneously. Pick one based on the
architecture you need, then understand its abstractions.

------------------------------------------------------------------------

# Part 14 --- Build an AI application with FastAPI

## 38. Why FastAPI?

FastAPI is a Python web framework for building HTTP APIs. It is useful
for exposing an AI service to a React/Next.js frontend or another
application.

Typical architecture:

``` text
React / Next.js frontend
        ↓ HTTP request
FastAPI backend
        ↓
Authentication + validation
        ↓
AI service / agent orchestration
        ├── LLM provider
        ├── Retrieval service
        ├── Business tools
        └── Database
        ↓
Validated response
        ↓
Frontend
```

### 38.1 Minimal FastAPI example

Install:

``` bash
pip install fastapi uvicorn
```

`main.py`:

``` python
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="AI Learning API")

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)

class AskResponse(BaseModel):
    answer: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    # Replace with a model/service call.
    answer = f"You asked: {request.question}"
    return AskResponse(answer=answer)
```

Run:

``` bash
uvicorn main:app --reload
```

Open the local `/docs` route to explore the interactive API
documentation.

For production, add authentication, rate limiting, structured logging,
timeouts, exception handling, CORS restrictions, secrets management and
monitoring.

------------------------------------------------------------------------

# Part 15 --- Testing and evaluating AI systems

## 39. Why evaluation matters

Traditional software tests often check deterministic outputs. LLM
outputs can vary, so AI applications need both normal software tests and
task-quality evaluations.

### 39.1 What to evaluate

**Model/task quality** - Correctness - Relevance - Completeness -
Instruction following - Format/schema validity - Groundedness -
Appropriate uncertainty

**RAG quality** - Retrieval recall and precision - Ranking quality -
Source correctness - Answer faithfulness - Citation accuracy

**Agent quality** - Task completion rate - Tool selection accuracy -
Argument validity - Number of steps - Recovery from tool errors -
Permission violations - Human approval behavior

**Operations** - Latency - Token usage - Cost per task - Error rate -
Availability - Rate-limit behavior

### 39.2 Build an evaluation dataset

Create a version-controlled set of representative cases:

``` json
[
  {
    "input": "What is our leave policy?",
    "expected_source": "hr_leave_policy.pdf",
    "must_include": ["annual leave"],
    "should_not_claim_without_evidence": ["unverified entitlement"]
  },
  {
    "input": "Check order ORD-101",
    "expected_tool": "get_order_status",
    "requires_authorization": true
  }
]
```

Use human-reviewed reference answers or criteria. Run the same
evaluation set after prompt, model, retrieval or code changes.

### 39.3 Testing layers

-   Unit tests: deterministic functions and tool logic.
-   Integration tests: database/API/model adapter behavior.
-   Contract tests: tool schemas and API payloads.
-   Evaluation tests: model quality on representative examples.
-   Security tests: prompt injection, authorization and data leakage.
-   Load tests: concurrency, latency and resource use.

------------------------------------------------------------------------

# Part 16 --- AI security and responsible engineering

## 40. Common risks

1.  Hallucination: plausible but unsupported output.
2.  Prompt injection: untrusted content tries to change agent behavior.
3.  Data leakage: private data appears in responses or logs.
4.  Excessive agency: agent has more permissions than required.
5.  Broken access control: user can retrieve another user's data.
6.  Unsafe tool execution: model-generated commands are run directly.
7.  Supply-chain risk: untrusted packages, servers or integrations.
8.  Denial of service: loops or oversized requests consume resources.
9.  Cost abuse: excessive model or tool calls.
10. Insecure output handling: generated HTML, SQL or code is trusted
    without validation.

## 41. Security checklist

-   Authenticate every user.
-   Authorize every data read and write on the server.
-   Use least-privilege credentials.
-   Keep secrets in a secret manager/environment, never source code.
-   Treat model output as untrusted input.
-   Validate schemas and enforce business rules in code.
-   Parameterize SQL queries.
-   Never execute arbitrary generated code in the main application
    process.
-   Isolate any necessary code execution in a restricted sandbox.
-   Require confirmation for payments, deletion, sending messages or
    other consequential actions.
-   Set rate, time, step and cost limits.
-   Redact sensitive values from logs.
-   Keep audit trails for tool actions.
-   Test prompt injection and cross-user data access.
-   Define retention and deletion policies.

An LLM should not be the final authority for identity, authorization,
payment amounts, compliance decisions or access control.

------------------------------------------------------------------------

# Part 17 --- Deployment and production architecture

## 42. From local prototype to production

``` text
Developer machine
    ↓
Git repository + tests
    ↓
CI pipeline
    ↓
Container image
    ↓
Deployment environment
    ↓
API service
    ├── Model provider
    ├── Database
    ├── Vector search
    ├── Cache / queue
    └── Monitoring
```

### 42.1 Production topics

-   Docker and containerization
-   Environment-specific configuration
-   Secrets management
-   CI/CD
-   Authentication and authorization
-   Database migrations and backups
-   Queue/background processing for long jobs
-   Caching where safe
-   Retry and timeout policies
-   Rate limiting
-   Observability and alerting
-   Cost dashboards
-   Versioned prompts and model configurations
-   Rollbacks and incident response

### 42.2 Suggested technology stack

A practical Python-first learning stack:

  Layer                  Suggested starting point
  ---------------------- ----------------------------------------------------
  Language               Python
  API                    FastAPI
  Validation             Pydantic
  Database               PostgreSQL
  Vector search          pgvector initially
  ML                     scikit-learn
  DL                     PyTorch
  LLM                    A hosted model API or a local model
  RAG                    Direct implementation first; add a framework later
  Agent orchestration    Direct Python loop first, then one framework
  Testing                pytest
  Packaging              Docker
  Frontend integration   Existing React / Next.js skills

This is a starting option, not the only correct stack.

------------------------------------------------------------------------

# Part 18 --- Practical projects: beginner to advanced

## 43. Project 1: ML prediction app

**Goal:** Predict a numeric value or category.

Learn: - pandas - preprocessing - train/test split - scikit-learn -
metrics - model serialization - FastAPI inference endpoint

Deliverable: an API that accepts input features and returns a
prediction.

## 44. Project 2: Text classifier

**Goal:** Classify support tickets into categories.

Learn: - Text preprocessing - TF-IDF - Logistic Regression or Naive
Bayes - Precision, recall and F1 - Error analysis

Deliverable: `/classify-ticket` endpoint.

## 45. Project 3: Document Q&A with RAG

**Goal:** Ask questions about a set of PDFs or internal documents.

Learn: - Parsing - Chunking - Embeddings - Vector search - Hybrid
retrieval - Citations - Access control - Groundedness evaluation

Deliverable: document assistant that cites source passages and says when
it cannot find evidence.

## 46. Project 4: Tool-using personal productivity agent

**Goal:** Help a user manage a task list using approved tools.

Tools: - `create_task` - `list_tasks` - `update_task` - `delete_task`
(confirmation required)

Learn: - Tool schemas - Model tool calling - State - Authorization -
Human approval - Audit logs

Deliverable: an agent that can interpret "Remind me to review the API
design tomorrow" and create a task only after validating the date and
user intent.

## 47. Project 5: Customer support agent

**Goal:** Answer policy questions and check order status.

Architecture: - RAG for policy documents. - Authorized order lookup
tool. - LLM for language understanding and response. - Human escalation
for uncertain or sensitive cases.

Deliverable: a support agent with citations, access checks and
escalation.

## 48. Project 6: Multi-agent research workflow

**Goal:** Produce a research brief from approved sources.

Roles: - Coordinator - Researcher - Analyst - Reviewer

Learn: - Task decomposition - Parallel execution - Shared state -
Conflict resolution - Source verification - Cost and latency evaluation

Deliverable: a source-backed report with a trace of the workflow. Do not
let agents invent sources or silently treat one agent's output as
verified truth.

------------------------------------------------------------------------

# Part 19 --- Suggested learning roadmap

## 49. A 16-week roadmap

Adjust the pace based on your available study time. Build something
small every week.

  ------------------------------------------------------------------------------
                          Week Focus                       Practical outcome
  ---------------------------- --------------------------- ---------------------
                             1 Python foundations, Git,    Python utilities and
                               virtual environments        tests

                             2 NumPy, pandas,              Explore a real
                               visualization, statistics   dataset
                               basics                      

                             3 Supervised ML:              House-price or churn
                               regression/classification   baseline

                             4 Unsupervised ML, metrics,   Customer
                               validation, leakage         segmentation +
                                                           evaluation

                             5 Neural networks, tensors,   Small PyTorch
                               backpropagation             classifier

                             6 CNN, sequence models,       Run a pretrained
                               Transformer concepts        model

                             7 LLM basics, tokens,         Text summarizer
                               inference, API use          

                             8 Prompt engineering, JSON    Structured extraction
                               schemas, validation         API

                             9 Embeddings and vector       Semantic search
                               search                      

                            10 RAG and retrieval           Document Q&A with
                               evaluation                  citations

                            11 Function calling and tool   One tool-using agent
                               design                      

                            12 Agent state, loops,         Task-management agent
                               approvals and memory        

                            13 Agent framework and MCP     Connect a controlled
                                                           external tool

                            14 FastAPI, PostgreSQL, Docker Deploy an AI API

                            15 Evaluation, security,       Test and harden the
                               tracing and cost            agent

                            16 Capstone project            Production-style AI
                                                           agent demo
  ------------------------------------------------------------------------------

## 50. What to learn deeply versus conceptually

**Learn deeply** - Python - Data structures and API development - ML
workflow and evaluation - LLM prompting and structured outputs -
Embeddings and RAG - Tool calling and agent control flow - State,
authorization and security - Testing and deployment

**Understand conceptually first** - Deriving neural network
mathematics - Training a foundation model from scratch - Distributed GPU
training - Advanced RL algorithms - Every vector database and agent
framework

Go deeper when a project requires it.

------------------------------------------------------------------------

# Part 20 --- Glossary

  Term                Simple explanation
  ------------------- ----------------------------------------------------------
  AI                  Broad field of intelligent computer systems
  ML                  Learning patterns from data
  DL                  ML using multi-layer neural networks
  GenAI               Models that generate content
  LLM                 Large language model
  Dataset             Collection of examples
  Feature             Input variable
  Label               Target answer
  Training            Learning model parameters
  Inference           Using a trained model
  Epoch               One pass over training data
  Batch               Group of examples processed together
  Loss                Measure of model error
  Gradient            Direction/rate information for parameter updates
  Overfitting         Learning training data too specifically
  Token               Unit processed by a language model
  Context window      Model's available input/output context
  Embedding           Vector representation of content
  Vector DB           Database supporting vector similarity search
  RAG                 Retrieval plus generation
  Chunking            Splitting content into retrieval units
  Reranking           Reordering search results by relevance
  Prompt              Instructions and context supplied to a model
  Tool calling        Model requests an application function
  Agent               Model-driven system that can choose steps and use tools
  Workflow            Explicitly defined sequence of operations
  State               Current task data and progress
  Memory              Selected information retained for future use
  MCP                 Protocol for connecting AI applications to tools/context
  Guardrail           Rule or control limiting unsafe behavior
  Evaluation          Measuring system quality
  Hallucination       Unsupported or fabricated model output
  Fine-tuning         Further training a pretrained model
  Transfer learning   Reusing learned representations for another task

------------------------------------------------------------------------

# Part 21 --- Interview and self-check questions

Try answering these without looking at the guide:

1.  What is the difference between AI, ML and DL?
2.  How does supervised learning differ from unsupervised learning?
3.  What is the difference between regression and classification?
4.  When would you use clustering?
5.  Why do we split data into train, validation and test sets?
6.  What is data leakage?
7.  What is overfitting? How can it be reduced?
8.  What is the difference between a parameter and a hyperparameter?
9.  How does a neural network learn?
10. What are forward propagation and backpropagation?
11. What is a Transformer?
12. What is an LLM and how does token generation work?
13. What is the difference between prompting and fine-tuning?
14. What are embeddings?
15. What is a vector database?
16. Explain the complete RAG pipeline.
17. What is the difference between dense and sparse retrieval?
18. What is tool calling?
19. What makes an application an agent rather than a chatbot?
20. What is the difference between an agent and a deterministic
    workflow?
21. Why does an agent need state?
22. What are short-term and long-term memory?
23. When should you use a multi-agent architecture?
24. What does MCP standardize?
25. How do you evaluate an agent?
26. How do you prevent unauthorized tool calls?
27. What is prompt injection?
28. Why should an LLM not make authorization decisions?
29. How would you deploy a RAG agent?
30. How would you monitor quality, latency and cost?

------------------------------------------------------------------------

# Part 22 --- Final mental model

Remember these distinctions:

``` text
AI       = the broad goal and field
ML       = learn patterns from data
DL       = learn using multi-layer neural networks
GenAI    = generate new content
LLM      = language model used for language tasks
Prompt   = instructions and context
Embedding= vector representation of content
RAG      = retrieve external evidence, then generate
Tool     = a controlled function/API the application can execute
Agent    = model + instructions + tools + state + control loop
MCP      = a protocol for connecting AI applications to tools/context
```

A practical path to your first useful agent:

``` text
Python
  → HTTP APIs and Pydantic
  → LLM inference
  → Prompting and structured output
  → Embeddings
  → Vector search
  → RAG
  → Tool/function calling
  → Agent loop and state
  → Memory and approvals
  → MCP and integrations
  → Evaluation and security
  → FastAPI + database + Docker deployment
```

**The most important engineering principle:** use AI for flexible
language understanding and decisions, but use ordinary code for
calculations, validation, permissions, transactions and other operations
that must be deterministic and auditable.

