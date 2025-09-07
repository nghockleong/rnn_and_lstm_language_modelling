import torch
import torch.nn as nn

class RNNLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(input_size=embedding_dim, hidden_size=hidden_size, dropout=dropout, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, batched_indices):
        batched_embeddings = self.embedding(batched_indices)
        rnn_output, hidden = self.rnn(batched_embeddings)
        output = self.output(rnn_output)
        return output, hidden

class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_size, dropout=dropout, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    # batch of 1D vectors
    def forward(self, batched_indices):
        # batch of 2D vectors
        batched_embeddings = self.embedding(batched_indices)
        lstm_output, hidden = self.lstm(batched_embeddings)
        output = self.output(lstm_output)
        return output, hidden
