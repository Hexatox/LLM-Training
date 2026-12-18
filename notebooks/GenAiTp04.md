Goal : Learn how to train a language model with reinforcement learning (RL), then use it in a project and deploy it as a web
app then share the code on GitHub.
Steps
Part A: Your project
Option 1: Programming
– The task: you describe what a function should do, and the model writes it. For example: “Write a function
that returns the largest number in a list.”
– The dataset (MBPP): about 1,000 small Python problems. Each one has a description and a few tests.
A test is a line of code like “if I give the function [3, 9, 2], it must return 9”.
– Reward function: the fraction of unit tests passed (the number of tests the function passes divided by
the total number of tests). The generated code is run in a subprocess with a time limit.
Option 2: Healthcare
– The task: the model reads a medical question together with the context, and answers yes, no or maybe.
– The dataset (PubMedQA): it is set of questions taken from medical research papers. Each one has an
question, context and the correct answer: yes, no or maybe.
– Reward function: 1 if the final answer is correct, 0
• Choose a project (Option 1 or Option 2).
• Choose any model for training.
• Define your train, validation and test sets and print their sizes.

• Use the reward function given for your option. Do not change it. Improve your model by changing one hyper-
parameter at a time and write every run in your experiment log.

• Train your best setup, then evaluate once on the test set.
• Show 5 examples.
• Save the model and push it to the Hugging Face Hub.

Part B: Web app
• Build a web app, with the tools of your choice, where a user can send an input to your model and see its answer.
• The app must use your trained model.
• Run the app and record a 1-minute video of it working (hosting it online is optional).
• Push the code to a public GitHub repository with the app code, a requirements file, and a README explaining
how to run it.

Forbidden
Any violation leads to disqualification:
• Using a paid API or an online service to generate answers in your app or in your training. The model must be
trained by you.
Allowed
• Using the free GPUs of Google Colab or Kaggle, and saving checkpoints to Google Drive or the Hugging Face
Hub.
• Choosing a small public model and any public dataset for your project.
• Using TRL, PEFT, Unsloth, Streamlit and other open-source libraries.
• Using a quantized model for deployment.

Deliverable:
• One executed notebook with Part B (reward curves, before/after metrics, experiments log).
• Your model on the Hugging Face Hub.
• A public GitHub repository, with README file contains: the task, a before/after results table, 5 examples
(including failures), the link to the live app (or the demo video), and how to run it.