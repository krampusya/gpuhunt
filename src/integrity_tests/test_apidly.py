import warnings

import pytest
import requests

from gpuhunt import AcceleratorVendor, CatalogItem
from gpuhunt._internal.constraints import find_accelerators
from gpuhunt.providers.apidly import GPU_NAME_MAP, PRICES_URL, TIMEOUT, ApidlyProvider
from integrity_tests.base import OffersIntegrityTests


class TestApidlyOffers(OffersIntegrityTests):
    @pytest.fixture(scope="class")
    def offers(self) -> list[CatalogItem]:
        return ApidlyProvider.from_env().get()

    # Apidly plans are GPU servers only
    def test_all_offers_have_gpus(self, offers: list[CatalogItem]) -> None:
        assert all(o.gpu_count > 0 for o in offers)

    def test_gpu_vendor_nvidia(self, offers: list[CatalogItem]) -> None:
        assert {o.gpu_vendor for o in offers} == {AcceleratorVendor.NVIDIA}

    # Unmapped models are skipped, so every published name must be a known GPU
    def test_gpu_names_known(self, offers: list[CatalogItem]) -> None:
        for offer in offers:
            assert offer.gpu_name and find_accelerators(names=[offer.gpu_name]), str(offer)

    def test_spot_cheaper_than_on_demand(self, offers: list[CatalogItem]) -> None:
        on_demand = {o.instance_name: o.price for o in offers if not o.spot}
        for offer in offers:
            if offer.spot and offer.instance_name in on_demand:
                assert offer.price <= on_demand[offer.instance_name], str(offer)


def test_real_world_apidly_gpu_models():
    """Warn about live ``gpu_model`` values that would be skipped as unmapped GPUs."""
    response = requests.get(PRICES_URL, timeout=TIMEOUT)
    response.raise_for_status()
    unknown = {
        plan["gpu_model"]
        for plan in response.json()["plans"]
        if plan.get("gpu_model") and plan["gpu_model"] not in GPU_NAME_MAP
    }
    if unknown:
        warnings.warn(
            f"Found {len(unknown)} Apidly GPU models without a gpuhunt GPU name:\n"
            + "".join(f"- {name}\n" for name in sorted(unknown))
        )
