import json
from datetime import date

import numpy as np
from django.core.management.base import BaseCommand

from website.priority_model import (
    FEATURES, LEVELS, MODEL_PATH, confusion, predict_proba, synthetic_dataset, train,
)


class Command(BaseCommand):
    help = 'Train the village priority classifier and save it to website/ml_models/priority_model.json.'

    def add_arguments(self, parser):
        parser.add_argument('--samples', type=int, default=6000)
        parser.add_argument('--seed', type=int, default=7)

    def handle(self, *args, samples, seed, **options):
        X, y = synthetic_dataset(samples, seed)
        split = int(samples * 0.8)
        model = train(X[:split], y[:split])

        predicted = predict_proba(model, X[split:]).argmax(axis=1)
        accuracy = float((predicted == y[split:]).mean())
        matrix = confusion(y[split:], predicted)

        model.update({
            'features': FEATURES,
            'levels': LEVELS,
            'trained_on': date.today().isoformat(),
            'samples': samples,
            'test_accuracy': round(accuracy, 4),
            'confusion_matrix': matrix.tolist(),
        })
        MODEL_PATH.write_text(json.dumps(model, indent=2))

        self.stdout.write(f'Trained on {split} scenarios, tested on {samples - split}.')
        self.stdout.write(f'Test accuracy: {accuracy:.1%}')
        self.stdout.write('Confusion matrix (rows = true, cols = predicted, order Low/Medium/High):')
        for level, row in zip(LEVELS, matrix):
            self.stdout.write(f'  {level:<7}{np.array2string(row)}')
        self.stdout.write(self.style.SUCCESS(f'Saved {MODEL_PATH}'))
