# Training and Evaluating RNN and LSTM for Language Modelling
This project aims to evaluate the model training and performance for RNN and LSTM for language modelling. The models were trained on the NLTK brown corpus with an 80-10-10 split, where the 10% validation split was used to tune hyperparameters: batch_size and learning_rate.

Models were built in PyTorch and Adam's optimizer was chosen for model training.

# Dependencies
## GPU usage

**Note:** You still need to install PyTorch libraries if you are not planning to run the scripts on GPU.

Firstly, you need CuDA installed on your machine.

Run the following code below if your machine does not have the most recent version of typing-extensions (at least that happened for mine)
```
pip install --upgrade typing-extensions
```

Do install PyTorch directly from the official PyTorch website using the following command:

```
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Python Library Dependencies
Library dependencies can be found in `requirements.txt`.

To install the dependencies, run the following command:
```
pip install -r requirements.txt
```

It is advised to do everything in a virtual environment to keep your working environment clean, in case of conflicting dependencies (existing vs what is required).

# Folder Structure
* `results/` contains all findings related to the project.
* `analysis.ipynb` is the main script which was used to generate all the findings in `results/`
* `models.py` contains the RNN and LSTM classes implemented which are then imported into `analysis.ipynb`
* `preprocess.py` and `utils.py` are functions to refactor and abstract the entire analysis so that the length of `analysis.ipynb` can be shortened.