"""Stage 02: Teacher-to-Student Logit Distillation Loss (KL-Divergence)."""
import torch
import torch.nn.functional as F


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor, temp: float = 2.0, alpha: float = 0.5) -> torch.Tensor:
    ce = F.cross_entropy(student_logits.view(-1, student_logits.size(-1)), labels.view(-1), ignore_index=-100)
    kl = F.kl_div(
        F.log_softmax(student_logits / temp, dim=-1),
        F.softmax(teacher_logits / temp, dim=-1),
        reduction="batchmean",
    ) * (temp ** 2)
    return alpha * kl + (1.0 - alpha) * ce
