"""BYOL-style spectrum consistency loss.

The student encodes a peak-dropped spectrum and must match the
teacher's (EMA) projection of the full spectrum via a predictor MLP.
Collapse is prevented by the predictor asymmetry, stop-gradient on
the teacher, and EMA updates.
"""

import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


class SpectrumConsistencyLoss(nn.Module):
    """BYOL-style loss on the spectrum (CLS) token.

    Owns the student projector and predictor.  The teacher projector
    is maintained externally via :class:`~alphanovo.model.ema.EMAModel`.

    Parameters
    ----------
    dim_model : int
        Input embedding dimensionality (encoder CLS token).
    projector_hidden_dim : int
        Hidden size of the projector MLP.
    projector_out_dim : int
        Output size of the projector (shared with predictor input).
    predictor_hidden_dim : int
        Hidden size of the predictor MLP.
    """

    def __init__(
        self,
        dim_model: int,
        projector_hidden_dim: int = 2048,
        projector_out_dim: int = 256,
        predictor_hidden_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(dim_model, projector_hidden_dim),
            nn.LayerNorm(projector_hidden_dim),
            nn.SiLU(),
            nn.Linear(projector_hidden_dim, projector_out_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(projector_out_dim, predictor_hidden_dim),
            nn.LayerNorm(predictor_hidden_dim),
            nn.SiLU(),
            nn.Linear(predictor_hidden_dim, projector_out_dim),
        )

    def forward(self, student_cls: Tensor, teacher_z: Tensor) -> Tensor:
        """Compute BYOL cosine-similarity loss.

        Parameters
        ----------
        student_cls : Tensor
            Student encoder CLS token of shape ``(B, D)``.
        teacher_z : Tensor
            Teacher projected CLS token of shape ``(B, proj_out)``.
            Must already be detached (produced under ``torch.no_grad``).

        Returns
        -------
        Tensor
            Scalar loss in ``[0, 4]``.
        """
        student_z = self.projector(student_cls)
        predicted = self.predictor(student_z)
        return _byol_loss(predicted, teacher_z)


def _byol_loss(predicted: Tensor, target: Tensor) -> Tensor:
    """Negative cosine similarity, shifted to ``[0, 4]``.

    Parameters
    ----------
    predicted : Tensor
        Student prediction of shape ``(B, D)``.
    target : Tensor
        Teacher target of shape ``(B, D)``, detached.

    Returns
    -------
    Tensor
        Scalar loss.
    """
    p = F.normalize(predicted, dim=-1)
    t = F.normalize(target.detach(), dim=-1)
    return 2 - 2 * (p * t).sum(dim=-1).mean()
