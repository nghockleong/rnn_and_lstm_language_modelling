import math
import time
from tqdm import tqdm

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

def truncate_sentence(sentence, seq_len):
    if len(sentence) > seq_len:
        return sentence[:seq_len]
    return sentence

def compute_perplexity(model, val_dataloader, device, vocab_size):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction='sum')
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for x_batch, y_batch in tqdm(val_dataloader, desc="Evaluating"):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits, hidden = model(x_batch)
            hidden = tuple(h.detach() for h in hidden)

            logits_flat = logits.view(-1, vocab_size)
            targets_flat = y_batch.view(-1)

            mask = targets_flat != 0
            valid_logits = logits_flat[mask]
            valid_targets = targets_flat[mask]

            loss = criterion(valid_logits, valid_targets)
            total_loss += loss.item()
            # ignore loss contributed to padding
            total_tokens += valid_targets.size(0)

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)

    model.train()
    return perplexity, total_loss, total_tokens

def train_model(model, train_dataloader, val_dataloader, num_epochs, device, learning_rate, vocab_size, max_grad_norm):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction='sum')
    
    train_results = []
    val_results = []
    for epoch in range(1, num_epochs + 1):
        start_train_time = time.time()
        total_train_loss = 0
        total_train_tokens = 0
        for x_batch, y_batch in tqdm(train_dataloader, desc = f'Epoch {epoch}'):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            output, hidden = model(x_batch)
            hidden = tuple(h.detach() for h in hidden)

            logits_flat = output.view(-1, vocab_size)   
            targets_flat = y_batch.view(-1)
            mask = targets_flat != 0
            valid_logits = logits_flat[mask]
            valid_targets = targets_flat[mask]

            loss = criterion(valid_logits, valid_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            total_train_loss += loss.item()
            total_train_tokens += valid_targets.size(0)
        
        train_elapsed = time.time() - start_train_time
        avg_train_loss = total_train_loss / total_train_tokens
        print(f"Average Loss: {round(avg_train_loss, 4)}")

        train_results.append(
            {
                'total_train_loss': total_train_loss
                , 'total_train_tokens': total_train_tokens
                , 'train_time': train_elapsed
            }
        )

        start_val_time = time.time()

        _, total_val_loss, total_val_tokens = \
            compute_perplexity(model, val_dataloader, device, vocab_size)

        val_elapsed = time.time() - start_val_time

        val_results.append(
            {
                'total_val_loss': total_val_loss
                , 'total_val_tokens': total_val_tokens
                , 'val_time': val_elapsed
            }
        )
        print('\n')

    return train_results, val_results

def update_best_hyperparam(model, best_hyperparam_dict, train_results, val_results, lr, batch_size):
    
    '''
    this dictionary should contain the best hyperparameter as well
    as all training information related to this hyperparameter
    '''

    latest_total_val_loss = val_results[-1]['total_val_loss']
    if best_hyperparam_dict == {}:
        best_hyperparam_dict.update({
            'model': model,
            'learning_rate': lr,
            'batch_size': batch_size,
            'train_results': train_results,
            'val_results': val_results
        })

    if latest_total_val_loss < best_hyperparam_dict['val_results'][-1]['total_val_loss']:
        best_hyperparam_dict.update({
            'model': model,
            'learning_rate': lr,
            'batch_size': batch_size,
            'train_results': train_results,
            'val_results': val_results
        })

def generate_text(trained_model, word_to_idx_dict, idx_to_word_dict
                  , start_word, seq_len, device, temperature):
    generated_text = [word_to_idx_dict[start_word]]
    for _ in range(seq_len - 1):
        # keep last seq_len tokens
        x = torch.tensor([generated_text[-seq_len:]], device=device)
        with torch.no_grad():
            logits, _ = trained_model(x)
            next_logits = logits[0, -1, :]/temperature
            probs = torch.softmax(next_logits, dim=-1)
            next_token_idx = torch.multinomial(probs, num_samples=1).item()
            generated_text.append(next_token_idx)

    return [idx_to_word_dict[idx] for idx in generated_text]

def generate_text_by_model(model, word_to_idx_dict, idx_to_word_dict
                           , start_word, seq_len, device, temperatures):
    res = []
    for temperature in temperatures:
        generated_text = ' '.join(
            generate_text(model, word_to_idx_dict, idx_to_word_dict, 
                               start_word, seq_len, device, temperature)
        )
        res.append(
            {
                'temperature': temperature
                , 'generate_text': generated_text
            }
        )
    return res

def plot_training_curves(model_name, best_train_results, best_val_results, results_path):
    train_loss_per_token = [
        x['total_train_loss'] / x['total_train_tokens'] for x in best_train_results
    ]
    val_loss_per_token = [
        x['total_val_loss'] / x['total_val_tokens'] for x in best_val_results
    ]
    epochs = list(range(1, len(train_loss_per_token) + 1))

    plt.plot(epochs, train_loss_per_token, marker='o', label=f"{model_name} Train")
    plt.plot(epochs, val_loss_per_token, marker='o', label=f"{model_name} Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss per Token")
    plt.title(f"Training Curves for {model_name}")
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{results_path}{model_name}_train_val_loss_curves.png')
    plt.show()