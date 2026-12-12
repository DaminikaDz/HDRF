def pytest_configure(config):
    config.addinivalue_line("markers", "dane: testy integracyjne na pobranych zbiorach E0 i E1 (ok. 2 min)")
