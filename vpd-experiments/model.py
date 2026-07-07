# Work in progress...
# The model class will soon be here

import torch
import torch.nn as nn



def generate_facts(n_facts, n_input_vocab, n_output_vocab, seed=0):
    if n_facts > n_input_vocab ** 2:
        raise ValueError(f"Cannot generate {n_facts} unique facts with a vocabulary of size {n_input_vocab} and input length 2. Maximum unique facts: {n_input_vocab ** 2}")

    targets = torch.arange(n_facts) % n_output_vocab
    targets, _ = targets.sort()

    generator = torch.Generator().manual_seed(seed)
    all_possible_inputs = torch.cartesian_prod(torch.arange(n_input_vocab), torch.arange(n_input_vocab))
    inputs = all_possible_inputs[torch.randperm(all_possible_inputs.size(0), generator=generator)[:n_facts]]

    return inputs, targets


class SimpleModel(nn.Module):

    def __init__(self, n_input_vocab, d_MLP, n_output_vocab, n_facts, seed=0):
        super().__init__()
        self.n_input_vocab = n_input_vocab
        self.d_MLP = d_MLP
        self.n_output_vocab = n_output_vocab

        self.first_token_emb = nn.Embedding(n_input_vocab, d_MLP)
        self.second_token_emb = nn.Embedding(n_input_vocab, d_MLP)

        self.unemb = nn.Linear(d_MLP, n_output_vocab, bias=False)

        # Generate and store the trainging data
        inputs, targets = generate_facts(n_facts=n_facts,
                                         n_input_vocab=n_input_vocab,
                                         n_output_vocab=n_output_vocab,
                                         seed=seed)
        
        self.register_buffer("inputs", inputs)
        self.register_buffer("targets", targets)
        self.register_buffer("seed", torch.tensor(seed))

    def forward(self, inputs, targets=None):
        x = self.first_token_emb(inputs[:, 0]) + self.second_token_emb(inputs[:, 1])
        x = torch.relu(x)
        logits = self.unemb(x)

        if targets is not None:
            loss = nn.functional.cross_entropy(logits, targets)
            return logits, loss
        else:   
            return logits

    def evaluate(self):
        with torch.no_grad():
            logits = self.forward(self.inputs)
            predictions = torch.argmax(logits, dim=1)
            accuracy = (predictions == self.targets).float().mean().item()
        return accuracy


class TwoHotModel(nn.Module):
    """SimpleModel reparameterized: both embedding tables concatenated into one
    (2 * n_input_vocab, d_MLP) matrix applied to a 2-hot input vector.

    Functionally identical to SimpleModel; exists to give parameter decomposition a
    different view of the same weights.
    """

    def __init__(self, n_input_vocab, d_MLP, n_output_vocab):
        super().__init__()
        self.n_input_vocab = n_input_vocab
        self.d_MLP = d_MLP
        self.n_output_vocab = n_output_vocab

        self.emb = nn.Linear(2 * n_input_vocab, d_MLP, bias=False)
        self.unemb = nn.Linear(d_MLP, n_output_vocab, bias=False)

    @classmethod
    def from_simple_model(cls, model):
        new = cls(model.n_input_vocab, model.d_MLP, model.n_output_vocab)
        with torch.no_grad():
            concat = torch.cat([model.first_token_emb.weight, model.second_token_emb.weight], dim=0)
            new.emb.weight.copy_(concat.T)
            new.unemb.weight.copy_(model.unemb.weight)
        new.register_buffer("inputs", model.inputs.clone())
        new.register_buffer("targets", model.targets.clone())
        return new

    def two_hot(self, inputs):
        offsets = torch.tensor([0, self.n_input_vocab], device=inputs.device)
        return nn.functional.one_hot(inputs + offsets, 2 * self.n_input_vocab).sum(dim=1).float()

    def forward(self, inputs, targets=None):
        x = self.emb(self.two_hot(inputs))
        x = torch.relu(x)
        logits = self.unemb(x)

        if targets is not None:
            loss = nn.functional.cross_entropy(logits, targets)
            return logits, loss
        else:
            return logits
