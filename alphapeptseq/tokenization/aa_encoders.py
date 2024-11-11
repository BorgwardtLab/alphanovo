import torch

from alphapeptseq.tokenization.sequence_tokeniser import (
    aa_comps,
    amino_acids
)

mod_elem_to_idx = {'C':0, 'H':1, 'N': 2, 'O': 3, 'P': 4, 'S': 5, '2H': 6, '13C': 7, '15N': 8, '18O': 9}

def parse_mod_formula(formula):
    """
    Parse a modification formula to a feature vector
    """
    feature = torch.zeros(len(mod_elem_to_idx.keys())+1)
    if len(formula)==0:
        return feature
    elems = formula.strip(")").split(")")
    for elem in elems:
        chem, num = elem.split("(")
        num = int(num)
        if chem in mod_elem_to_idx:
            feature[mod_elem_to_idx[chem]] = num
        else:
            feature[-1] += num
    return feature


class CompositionEncoder(torch.nn.Module):
    """
    Encoder for AAs with PTMs. Can be used as a replacement for nn.Embedding as follows
    self.aa_encoder = CompositionEncoder(self.alphabet.tokens, dim_model)
    """
    def __init__(self, tokens, output_dim):
        super().__init__()
        self.use_onehot_modification = True
        self.tokens = tokens
        self.tok_to_idx = {tok: i for i, tok in enumerate(self.tokens)}
        self.idx_to_tok = {i: tok for i, tok in enumerate(self.tokens)}
        self.padding_idx = self.tok_to_idx["<pad>"]
        self.cls_idx = self.tok_to_idx["<cls>"]
        self.eos_idx = self.tok_to_idx["<eos>"]
        self.mask_idx = self.tok_to_idx["<mask>"]
        self.unk_idx = self.tok_to_idx["<unk>"]

        self.idx_to_formula = {i: aa_comps.get(tok, "") for  i, tok in enumerate(self.tokens)}
        self.comp_dim = len(mod_elem_to_idx.keys())+1


        if self.use_onehot_modification:
            idx_to_feature = torch.zeros(len(tokens), len(amino_acids) + self.comp_dim)
        else:
            idx_to_feature = torch.zeros(len(tokens), len(tokens) + self.comp_dim)
        for idx, token in enumerate(tokens):
            if token == self.tok_to_idx["<pad>"]:
                continue
            feature = torch.zeros(idx_to_feature.shape[1])
            if self.use_onehot_modification:
                toks = token.strip(']').split('@')
                aa_idx = self.tok_to_idx.get(toks[-1], -1)
            else:
                aa_idx = self.tok_to_idx.get(token, -1)
            if aa_idx>=0:
                feature[aa_idx] = 1
            feature[-self.comp_dim:] = parse_mod_formula( aa_comps.get(token, "") )
            idx_to_feature[idx] = feature
        self.register_buffer("idx_to_feature", idx_to_feature)

        self.encode = torch.nn.Linear(feature.shape[0], output_dim)


    def forward(self, idxs: torch.Tensor) -> torch.Tensor:
        X = self.idx_to_feature[idxs]
        return self.encode(X)
