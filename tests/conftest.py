"""Shared fixtures.

``aiida_tmp_profile`` loads a throw-away in-memory AiiDA profile (``SqliteTempBackend``),
so builder tests can create real ``StructureData``/``InstalledCode`` nodes without a
PostgreSQL database or RabbitMQ.
"""

import pytest


@pytest.fixture(scope="session")
def aiida_tmp_profile():
    aiida = pytest.importorskip("aiida")
    from aiida.storage.sqlite_temp import SqliteTempBackend

    profile = SqliteTempBackend.create_profile("aiida-gw-tests")
    aiida.load_profile(profile, allow_switch=True)
    return profile


@pytest.fixture(scope="session")
def cp2k_code(aiida_tmp_profile):
    from aiida.orm import Computer, InstalledCode

    computer = Computer(
        label="localhost-test",
        hostname="localhost",
        transport_type="core.local",
        scheduler_type="core.direct",
        workdir="/tmp/aiida-gw-tests",
    ).store()
    return InstalledCode(computer=computer, filepath_executable="/bin/true", default_calc_job_plugin="cp2k").store()


@pytest.fixture
def structure_from_ase(aiida_tmp_profile):
    from aiida.orm import StructureData

    def _make(atoms):
        return StructureData(ase=atoms)

    return _make
