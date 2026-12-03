"""Test-split evaluation of one Final02 model with the unchanged Final02 'standard' measurement code.

Only two things differ from validation: the images are the reserved test split, and the summary says so.
"""
import argparse
import json
from pathlib import Path

from eq2445.data import ImageDataset
from research.evaluate import balanced_records
from final02.evaluate import Evaluation
from . import protocol as P


class TestEvaluation(Evaluation):
    def __init__(self, spec, out, checkpoint=None, device='cuda', psnr_only=False):
        if spec.get('family') != 'standard' or spec.get('weights') != P.WEIGHTS:
            raise ValueError('The frozen test protocol uses the standard family with EMA weights')
        super().__init__(spec, out, checkpoint, device, psnr_only)

    def validation(self, root, manifest, size):          # called by Evaluation.__init__; returns the TEST split
        dataset = ImageDataset(root, manifest, 'test', size)
        dataset.records = balanced_records(dataset.records, self.spec['limit'])
        if len(dataset) != self.spec['limit'] or any(r['split'] != 'test' for r in dataset.records):
            raise ValueError('Test selection changed')
        return dataset

    def run(self):
        meta = super().run()
        meta.update(split='test', final_test_used=True, test_package_sha256=P.implementation_hash(),
                    protocol_document_sha256=P.file_hash(P.ROOT/P.PROTOCOL_DOCUMENT))
        (self.out/'summary.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
        return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--spec', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--psnr-only', action='store_true')
    a = p.parse_args()
    TestEvaluation(json.loads(a.spec.read_text()), a.out, a.checkpoint, a.device, a.psnr_only).run()


if __name__ == '__main__':
    main()
