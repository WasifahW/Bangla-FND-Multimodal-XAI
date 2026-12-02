#!/bin/bash
MODELS="$1"
for subset in master_enriched RandomSwap SemanticSwap AdversarialEdit LinguisticAttack AdversarialGen; do
  for model in $MODELS; do
    echo "=== $model / $subset ==="
    python /content/drive/MyDrive/bangla_fnd/src/train.py --model $model --subset $subset
  done
done
