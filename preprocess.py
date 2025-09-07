import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

# Mapping should only be created using train and validation set as test set is unseen
def create_word_to_idx_mappings_and_vice_versa(train_sentences, val_sentences):
    word_to_idx_dict = {
        word: i
            for i, word in enumerate(
            set(token for sentence in train_sentences for token in sentence) \
            .union(
                set(token for sentence in val_sentences for token in sentence)
            )
        , start=1)
    }
    word_to_idx_dict['<PADDING>'] = 0
    word_to_idx_dict['<UNK_WORD>'] = len(word_to_idx_dict)
    idx_to_word_dict = {i: word for word, i in word_to_idx_dict.items()}
    return word_to_idx_dict, idx_to_word_dict

def convert_tokens_to_padded_indices(word_to_idx_dict, list_of_tokenized_sentences, seq_len):
    tokenized_sentence_indices = [
        torch.tensor(
            [word_to_idx_dict.get(word, word_to_idx_dict['<UNK_WORD>']) for word in sentence], dtype=torch.long) \
            for sentence in list_of_tokenized_sentences
    ]
    first_sentence = tokenized_sentence_indices[0]
    if len(first_sentence) < seq_len:
        pad_length = seq_len - len(first_sentence)
        first_sentence = torch.cat([torch.full((pad_length,), 0, dtype=torch.long), first_sentence])
        tokenized_sentence_indices[0] = first_sentence
        
    return pad_sequence(tokenized_sentence_indices, batch_first=True, padding_side='left')

class TextDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return self.data.size(0)
    
    def __getitem__(self, idx):
        sentence = self.data[idx]
        x = sentence[:-1]
        y = sentence[1:]
        return x, y