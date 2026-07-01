from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import Inception_V3_Weights, inception_v3


# Auxiliary feature dimension in InceptionV3 (output of AuxLogits before fc)
_AUX_FEATURE_DIM = 768
# Main feature dimension (output of backbone before fc)
_MAIN_FEATURE_DIM = 2048


class InceptionV3Encoder(nn.Module):
    """InceptionV3 backbone that exposes raw features on both the main path
    (2048-dim) and the auxiliary path (768-dim, training only).

    Freeze behaviour matches the original CBM repo: when freeze_backbone=True,
    all parameters whose dotted name does NOT contain 'fc' are frozen.  This
    keeps the two concept-head FC layers (and the aux FC layer) trainable while
    locking the convolutional stem.
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        super().__init__()

        weights = Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None

        # transform_input MUST be pinned explicitly: torchvision forces it True
        # whenever weights != None (pretrained), but leaves it False otherwise.
        # That means a model built with pretrained=True (training) and one built
        # with pretrained=False (inference: make_concept_dataset / eval / stage-2
        # _predict_concepts) run *different* forward passes on the same weights.
        # Pin it True everywhere so train and inference are identical.
        backbone = inception_v3(
            weights=weights,
            aux_logits=True,
            init_weights=not pretrained,
            transform_input=True,
        )

        # Replace both classifier heads with Identity so we get raw features.
        # Main path: 2048-dim.  Aux path: 768-dim.
        backbone.fc = nn.Identity()
        backbone.AuxLogits.fc = nn.Identity()

        self.backbone = backbone

        if freeze_backbone:
            # Match original: freeze everything except layers named '…fc…'
            for name, param in self.backbone.named_parameters():
                if "fc" not in name:
                    param.requires_grad = False

    def forward(
        self, images: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Training  → (main_features [B, 2048], aux_features [B, 768])
        Eval      → main_features [B, 2048]
        """
        outputs = self.backbone(images)
        if self.training:
            # InceptionOutputs namedtuple: .logits = main, .aux_logits = aux
            return outputs.logits, outputs.aux_logits
        # Eval: plain tensor
        if isinstance(outputs, torch.Tensor):
            return outputs
        return outputs.logits


class ConceptPredictor(nn.Module):
    """Maps images to per-concept logits.

    During training returns (main_concept_logits, aux_concept_logits) so the
    training loop can apply the 1.0 / 0.4 weighting from the original paper.
    During eval returns only main_concept_logits.
    """

    def __init__(
        self,
        num_concepts: int,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        super().__init__()

        self.encoder = InceptionV3Encoder(
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )

        # Main path: 2048 → num_concepts
        self.concept_head = nn.Linear(_MAIN_FEATURE_DIM, num_concepts)
        # Aux path:  768  → num_concepts  (used only during training)
        self.aux_concept_head = nn.Linear(_AUX_FEATURE_DIM, num_concepts)

    def forward(
        self, images: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            main_features, aux_features = self.encoder(images)
            return self.concept_head(main_features), self.aux_concept_head(aux_features)
        else:
            main_features = self.encoder(images)
            return self.concept_head(main_features)


class ConceptClassifier(nn.Module):
    """Linear C → Y head: num_concepts → num_classes (no hidden layer)."""

    def __init__(self, num_concepts: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(num_concepts, num_classes)

    def forward(self, concepts: torch.Tensor) -> torch.Tensor:
        return self.classifier(concepts)


class MLPClassifier(nn.Module):
    """Two-layer MLP C → Y head: num_concepts → hidden_dim → num_classes.

    Used as the large linear baseline in Experiment 2 (112 → 512 → 200),
    roughly capacity-matched to the large ANFIS (k=4 rules).
    """

    def __init__(self, num_concepts: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(num_concepts, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, concepts: torch.Tensor) -> torch.Tensor:
        return self.classifier(concepts)


class FirstOrderANFISClassifier(nn.Module):
    """First-order Takagi-Sugeno ANFIS classifier.

    Each class has its own bank of *num_rules* fuzzy rules.  Each rule has:
      - Gaussian antecedents over the concept inputs (one Gaussian per concept).
      - A first-order linear consequent: w · c + b.

    The class score is the softmax-weighted sum of rule outputs (defuzzification).

    Input: concept activations in [0, 1] (post-sigmoid from the bottleneck).
    Output: class logits of shape (B, num_classes).
    """

    def __init__(
        self,
        num_concepts: int,
        num_classes: int,
        num_rules: int = 1,
    ):
        super().__init__()

        if num_rules < 1:
            raise ValueError("num_rules must be at least 1")

        self.num_concepts = num_concepts
        self.num_classes = num_classes
        self.num_rules = num_rules

        # Rule antecedents: Gaussian centres and log-sigmas
        self.rule_centers = nn.Parameter(torch.empty(num_classes, num_rules, num_concepts))
        self.rule_log_sigmas = nn.Parameter(torch.empty(num_classes, num_rules, num_concepts))

        # First-order consequents: linear weights + bias per rule
        self.rule_consequent_w = nn.Parameter(torch.empty(num_classes, num_rules, num_concepts))
        self.rule_consequent_b = nn.Parameter(torch.empty(num_classes, num_rules))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Initialise centres uniformly in [0, 1] so rules start distributed
        # across both binary poles rather than clustered at 0.5.
        nn.init.uniform_(self.rule_centers, 0.0, 1.0)
        # Start with narrow-ish widths (softplus(0) ≈ 0.69 → sigma ≈ 0.69)
        # so memberships are sensitive to binary inputs from the start.
        nn.init.constant_(self.rule_log_sigmas, 0.0)
        nn.init.uniform_(self.rule_consequent_w, -0.5, 0.5)
        # Spread initial biases so classes are distinguishable at init
        class_bias = torch.linspace(-1.0, 1.0, steps=self.num_classes).unsqueeze(1)
        rule_offsets = torch.linspace(-0.25, 0.25, steps=self.num_rules).unsqueeze(0)
        with torch.no_grad():
            self.rule_consequent_b.copy_(class_bias + rule_offsets)

    def forward(self, concepts: torch.Tensor) -> torch.Tensor:
        # concepts: (B, M)  — already sigmoid-transformed, values in [0, 1]
        centers = self.rule_centers.unsqueeze(0)          # (1, C, R, M)
        sigmas = F.softplus(self.rule_log_sigmas).unsqueeze(0) + 1e-6  # (1, C, R, M)
        x = concepts.unsqueeze(1).unsqueeze(2)            # (B, 1, 1, M)

        # Gaussian membership per concept, then arithmetic mean across concepts.
        # Arithmetic mean avoids the geometric mean collapse: with K=112 binary-ish
        # inputs, the geometric mean (exp of log-mean) drives all firing strengths
        # to ~0 whenever any irrelevant concept has low membership, destroying the
        # gate.  Arithmetic mean stays in (0, 1] and aggregates like a soft majority
        # vote: the gate is strong when most relevant concepts match the prototype.
        membership = torch.exp(-0.5 * ((x - centers) / sigmas).pow(2))  # (B, C, R, M)
        rule_weights = membership.mean(dim=-1)                           # (B, C, R) — arithmetic mean, stable gate

        # First-order consequent: w · x + b
        w = self.rule_consequent_w.unsqueeze(0)   # (1, C, R, M)
        b = self.rule_consequent_b.unsqueeze(0)   # (1, C, R)
        rule_outputs = (w * x).sum(dim=-1) + b    # (B, C, R)

        # Defuzzify: weighted sum over rules → class logits
        return (rule_weights * rule_outputs).sum(dim=-1)  # (B, C)


class DCNFISClassifier(nn.Module):
    """DCNFIS-style fuzzy C → Y head (log-space, additive firing).

    Motivation (Exp 5): the multiplicative FirstOrderANFISClassifier gates the
    consequent by an arithmetic mean of 112 Gaussian memberships.  Averaging
    over M=112 shrinks the gate's sample-to-sample variance by ~M², so the gate
    becomes effectively constant (measured: std≈0.02, freezing it costs 0.2pp)
    and the antecedent params receive no gradient — ANFIS degenerates into an
    averaged bank of linear consequents and never beats a plain MLP.

    DCNFIS fixes both failure modes by working entirely in log space:

      Layer 1  log-membership   M_jr = -0.5 * beta_jr * (x_j - mu_jr)^2
      Layer 2  firing strength  omega_r = sum_j M_jr          (SUM, not mean)
      Layer 3  rule logit       zeta_r  = s * omega_r + (w_r . x + b_r)
      Layer 4  class logit      z_c     = logsumexp_r zeta_{c,r}

    Two consequences vs. the multiplicative version:
      * The SUM over concepts accumulates variance instead of averaging it
        away, so the firing strength is genuinely input-dependent again.
      * Firing is ADDED to the consequent (an input-dependent log-prior over
        rules) rather than multiplying it, then softmax'd via the loss.  Nothing
        collapses to zero and nothing explodes, so mu/beta get real gradient and
        actually train.  The -0.5*beta*(x-mu)^2 term also makes this an
        RBF + linear hybrid: the squared-distance-to-prototype aggregation
        degrades gracefully under concept *flips* (a few wrong concepts add
        bounded distance) rather than swinging a linear logit arbitrarily.

    A learnable scalar firing scale `s = softplus(raw_gate_scale)` balances the
    omega term (a sum of M terms) against the O(1) consequent so softmax does
    not saturate; the model can tune it during training.

    Input: concept activations in [0, 1] (post-sigmoid). Output: class logits
    (B, num_classes); apply softmax / CrossEntropyLoss downstream.

    Rule aggregation within a class (Layer 4) is configurable via
    `aggregation`:

      "logsumexp" (default, original behaviour)
        z_c = logsumexp_r zeta_{c,r}
        A smooth-max over rules. Note this grows with num_rules (more rules
        that fire ⇒ larger z_c), so its scale is not directly comparable
        across different R.

      "weighted_avg"
        weights_{c,r} = softmax_r(omega_{c,r})   # normalized firing strength
        z_c           = sum_r weights_{c,r} * zeta_{c,r}
        This is the classic Takagi-Sugeno-Kang weighted-average aggregation:
        each rule's contribution is weighted by how strongly its antecedent
        fired (relative to the other rules of the same class), and the
        result is a convex combination of the per-rule logits — bounded in
        [min_r zeta_{c,r}, max_r zeta_{c,r}] regardless of R.
    """

    def __init__(
        self,
        num_concepts: int,
        num_classes: int,
        num_rules: int = 1,
        aggregation: str = "logsumexp",
    ):
        super().__init__()

        if num_rules < 1:
            raise ValueError("num_rules must be at least 1")
        if aggregation not in ("logsumexp", "weighted_avg"):
            raise ValueError("aggregation must be 'logsumexp' or 'weighted_avg'")

        self.num_concepts = num_concepts
        self.num_classes = num_classes
        self.num_rules = num_rules
        self.aggregation = aggregation

        # Antecedents: Gaussian centres and raw widths (beta = softplus(raw)).
        self.rule_centers = nn.Parameter(torch.empty(num_classes, num_rules, num_concepts))
        self.rule_raw_beta = nn.Parameter(torch.empty(num_classes, num_rules, num_concepts))

        # First-order consequents: linear weights + bias per rule.
        self.rule_consequent_w = nn.Parameter(torch.empty(num_classes, num_rules, num_concepts))
        self.rule_consequent_b = nn.Parameter(torch.empty(num_classes, num_rules))

        # Global firing scale (positive via softplus); init so s ≈ 1.
        self.raw_gate_scale = nn.Parameter(torch.tensor(0.5413))  # softplus(0.5413) ≈ 1.0

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Centres spread across both binary poles, not clustered at 0.5.
        nn.init.uniform_(self.rule_centers, 0.0, 1.0)
        # beta = softplus(0.5413) ≈ 1.0 → moderate, trainable widths.
        nn.init.constant_(self.rule_raw_beta, 0.5413)
        nn.init.uniform_(self.rule_consequent_w, -0.5, 0.5)
        # Spread initial biases so classes are distinguishable at init.
        class_bias = torch.linspace(-1.0, 1.0, steps=self.num_classes).unsqueeze(1)
        rule_offsets = torch.linspace(-0.25, 0.25, steps=self.num_rules).unsqueeze(0)
        with torch.no_grad():
            self.rule_consequent_b.copy_(class_bias + rule_offsets)

    def forward(self, concepts: torch.Tensor) -> torch.Tensor:
        # concepts: (B, M) — already sigmoid-transformed, values in [0, 1].
        x = concepts.unsqueeze(1).unsqueeze(2)               # (B, 1, 1, M)
        centers = self.rule_centers.unsqueeze(0)             # (1, C, R, M)
        beta = F.softplus(self.rule_raw_beta).unsqueeze(0)   # (1, C, R, M) > 0

        # Layer 1–2: log-membership, then firing strength = SUM over concepts.
        log_membership = -0.5 * beta * (x - centers).pow(2)  # (B, C, R, M)
        omega = log_membership.sum(dim=-1)                   # (B, C, R) — log firing

        # First-order consequent: w · x + b
        w = self.rule_consequent_w.unsqueeze(0)              # (1, C, R, M)
        b = self.rule_consequent_b.unsqueeze(0)              # (1, C, R)
        consequent = (w * x).sum(dim=-1) + b                 # (B, C, R)

        # Layer 3: ADD scaled firing to consequent (log-space gate, no collapse).
        scale = F.softplus(self.raw_gate_scale)
        zeta = scale * omega + consequent                    # (B, C, R)

        # Layer 4 (pre-softmax): aggregate rules of the same class → class logits.
        if self.aggregation == "weighted_avg":
            # TSK weighted average: normalize firing strength across the R
            # rules of each class, then take a convex combination of zeta.
            rule_weights = F.softmax(omega, dim=-1)          # (B, C, R), sums to 1 over R
            return (rule_weights * zeta).sum(dim=-1)         # (B, C)
        return torch.logsumexp(zeta, dim=-1)                 # (B, C)


class JointCBM(nn.Module):
    """Joint Concept Bottleneck Model with sigmoid bottleneck.

    Matches the 'Joint + sigmoid' configuration from Koh et al. (2020):
      X → concept logits (InceptionV3) → sigmoid → concept probs → Y (linear or ANFIS)

    During training, the InceptionV3 auxiliary branch is also active.  Both
    the main and aux paths produce concept logits and class logits.  The
    training loop should weight them 1.0 (main) and 0.4 (aux), matching the
    original.

    forward() returns a dict:
      Training:
        concept_logits      [B, num_concepts]   main path, pre-sigmoid
        aux_concept_logits  [B, num_concepts]   aux  path, pre-sigmoid
        concept_probs       [B, num_concepts]   sigmoid(concept_logits)
        class_logits        [B, num_classes]    from main concept probs
        aux_class_logits    [B, num_classes]    from aux  concept probs
      Eval:
        concept_logits      [B, num_concepts]
        concept_probs       [B, num_concepts]
        class_logits        [B, num_classes]
    """

    def __init__(
        self,
        num_concepts: int,
        num_classes: int,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        num_rules: int = 4,
        classifier_kind: str = "linear",
    ):
        super().__init__()

        self.concept_predictor = ConceptPredictor(
            num_concepts=num_concepts,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )

        if classifier_kind == "linear":
            self.concept_classifier = ConceptClassifier(
                num_concepts=num_concepts,
                num_classes=num_classes,
            )
        elif classifier_kind == "anfis":
            self.concept_classifier = FirstOrderANFISClassifier(
                num_concepts=num_concepts,
                num_classes=num_classes,
                num_rules=num_rules,
            )
        else:
            raise ValueError("classifier_kind must be 'linear' or 'anfis'")

        self.classifier_kind = classifier_kind

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.training:
            main_concept_logits, aux_concept_logits = self.concept_predictor(images)
            main_concept_probs = torch.sigmoid(main_concept_logits)
            aux_concept_probs = torch.sigmoid(aux_concept_logits)
            return {
                "concept_logits": main_concept_logits,
                "aux_concept_logits": aux_concept_logits,
                "concept_probs": main_concept_probs,
                "class_logits": self.concept_classifier(main_concept_probs),
                "aux_class_logits": self.concept_classifier(aux_concept_probs),
            }
        else:
            concept_logits = self.concept_predictor(images)
            concept_probs = torch.sigmoid(concept_logits)
            return {
                "concept_logits": concept_logits,
                "concept_probs": concept_probs,
                "class_logits": self.concept_classifier(concept_probs),
            }
