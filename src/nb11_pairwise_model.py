from torch import nn


class PersonalExpressionHead(nn.Module):
    def __init__(self, embedding_dim=3072, center_bins=10):
        super().__init__()
        self.center_bins = center_bins
        self.attention = nn.Linear(embedding_dim, 1)
        self.prediction = nn.Linear(embedding_dim, 1)

    def forward(self, embeddings):
        start = (embeddings.shape[1] - self.center_bins) // 2
        central = embeddings[:, start:start + self.center_bins]
        weights = self.attention(central).softmax(dim=1)
        pooled = (weights * central).sum(dim=1)
        return self.prediction(pooled).squeeze(-1)


class PersonalExpressionModel(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, sequences):
        n_donors, n_haplotypes, length, _ = sequences.shape

        embeddings = self.backbone.encode(
            sequences.reshape(-1, length, 4),
            organism_index=0,
            resolutions=(128,),
            channels_last=True,
        )["embeddings_128bp"]

        haplotype_predictions = self.head(embeddings)
        return haplotype_predictions.reshape(
            n_donors, n_haplotypes
        ).mean(dim=1)
