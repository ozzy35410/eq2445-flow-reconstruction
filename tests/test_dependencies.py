from importlib import metadata
from types import SimpleNamespace
import unittest

from scripts.check_dependencies import check


class DependencyTests(unittest.TestCase):
    def lookup(self, packages):
        def get(name):
            if name not in packages:
                raise metadata.PackageNotFoundError(name)
            version, requires = packages[name]
            return SimpleNamespace(version=version, requires=requires)
        return get

    def test_unrelated_host_conflict_does_not_block_project(self):
        installed = {'numpy': ('1.26.4', []), 'project-lib': ('1.0', ['numpy<2']),
                     'cupy': ('14.0', ['numpy>=2'])}
        result = check(['project-lib'], self.lookup(installed))
        self.assertTrue(result['ready'])
        self.assertNotIn('cupy', result['packages'])

    def test_transitive_version_conflict_is_rejected(self):
        installed = {'project-lib': ('1', ['child>=2']), 'child': ('1.0', [])}
        result = check(['project-lib'], self.lookup(installed))
        self.assertFalse(result['ready'])
        self.assertIn('installed 1.0', result['errors'][0])

    def test_missing_transitive_package_is_rejected(self):
        result = check(['project-lib'], self.lookup({'project-lib': ('1', ['missing'])}))
        self.assertFalse(result['ready'])
        self.assertIn('missing', result['errors'][0])

    def test_platform_markers_and_extras_are_respected(self):
        installed = {'project-lib': ('1', ['win-only; sys_platform == "win32"',
                                          'optional; extra == "plots"'])}
        self.assertTrue(check(['project-lib'], self.lookup(installed), {'sys_platform':'linux'})['ready'])
        result = check(['project-lib[plots]'], self.lookup(installed), {'sys_platform':'linux'})
        self.assertFalse(result['ready'])
        self.assertEqual(len(result['errors']), 1)
        self.assertIn('optional', result['errors'][0])

    def test_cycles_terminate_and_cuda_local_version_is_accepted(self):
        installed = {'torch': ('2.10.0+cu128', ['helper']), 'helper': ('1', ['torch==2.10.0'])}
        self.assertTrue(check(['torch==2.10.0'], self.lookup(installed))['ready'])

    def test_multiple_constraints_are_all_checked(self):
        installed = {'a': ('1', ['child>=2']), 'b': ('1', ['child<2']), 'child': ('2', [])}
        self.assertFalse(check(['a', 'b'], self.lookup(installed))['ready'])


if __name__ == '__main__':
    unittest.main()
