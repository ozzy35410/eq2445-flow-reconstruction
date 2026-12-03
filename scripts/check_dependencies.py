"""Validate project requirements and their active transitive dependencies."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import sys

try:
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
except ModuleNotFoundError:
    # Older OS Python installations may only ship setuptools' bundled parser.
    from pkg_resources.extern.packaging.markers import default_environment
    from pkg_resources.extern.packaging.requirements import Requirement
    from pkg_resources.extern.packaging.utils import canonicalize_name


def check(requirements, lookup=metadata.distribution, environment=None):
    environment = dict(default_environment(), **(environment or {}))
    pending = [(Requirement(line), ('',), 'project') for line in requirements]
    visited, installed, errors = set(), {}, set()
    while pending:
        requirement, parent_extras, parent = pending.pop()
        if requirement.marker and not any(
            requirement.marker.evaluate(dict(environment, extra=extra)) for extra in parent_extras
        ):
            continue
        name = str(canonicalize_name(requirement.name))
        try:
            distribution = lookup(name)
        except metadata.PackageNotFoundError:
            errors.add('%s requires %s, which is missing' % (parent, requirement))
            continue
        installed[name] = distribution.version
        if requirement.url:
            errors.add('Direct URL provenance requires manual verification: ' + str(requirement))
        if not requirement.specifier.contains(distribution.version, prereleases=True):
            errors.add('%s requires %s, installed %s' % (parent, requirement, distribution.version))
        active_extras = tuple(sorted({''} | set(requirement.extras)))
        key = (name, active_extras)
        if key in visited:
            continue
        visited.add(key)
        for child in distribution.requires or []:
            pending.append((Requirement(child), active_extras, name))
    return dict(scope='project requirements and active transitive dependencies; not the entire host environment',
                ready=not errors, packages=dict(sorted(installed.items())), errors=sorted(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requirements', type=Path, default=Path(__file__).resolve().parents[1]/'requirements.txt')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    requirements = [line.strip() for line in args.requirements.read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith('#')]
    report = check(requirements)
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + '\n')
    print(result)
    return 0 if report['ready'] else 1


if __name__ == '__main__':
    sys.exit(main())
