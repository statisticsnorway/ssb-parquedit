from unittest.mock import MagicMock

import pytest

from ssb_parquedit.functions import create_config
from ssb_parquedit.functions import get_bucket_name
from ssb_parquedit.functions import get_dapla_environment
from ssb_parquedit.functions import get_dapla_group
from ssb_parquedit.functions import get_dapla_user
from ssb_parquedit.functions import get_kvekk_host
from ssb_parquedit.functions import get_kvekk_token
from ssb_parquedit.functions import get_team_name


class TestGetDaplaGroup:
    def test_dapla_group_env_var_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DAPLA_GROUP_CONTEXT", False)
        out = get_dapla_group()
        assert out == ""

    def test_dapla_group_env_var_is_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "test")
        out = get_dapla_group()
        assert out == "test"


class TestGetTeamName:
    def test_get_team_name_env_var_not_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DAPLA_GROUP_CONTEXT", False)
        out = get_team_name()
        assert out == ""

    def test_get_team_name_name_has_no_line(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "test")
        out = get_team_name()
        assert out == "tes"

    def test_get_team_name_has_line(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "testa-testb")
        out = get_team_name()
        assert out == "testa"

    def test_has_two_lines(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "testa-testb-testc")
        out = get_team_name()
        assert out == "testa-testb"

    def test_lines_side_by_side(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "testa-testb--testc")
        out = get_team_name()
        assert out == "testa-testb-"

    def test_line_at_end(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "testa-")
        out = get_team_name()
        assert out == "testa"


class TestGetBucketName:
    def test_no_env_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DAPLA_ENVIRONMENT", False)
        monkeypatch.delenv("DAPLA_GROUP_CONTEXT", False)
        out = get_bucket_name()

        assert out == "ssb--data-produkt-"

    def test_only_team_name_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "testa-testb")
        monkeypatch.delenv("DAPLA_ENVIRONMENT", False)
        out = get_bucket_name()

        assert out == "ssb-testa-data-produkt-"

    def test_only_dapla_environment_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DAPLA_GROUP_CONTEXT", False)
        monkeypatch.setenv("DAPLA_ENVIRONMENT", "testb")
        out = get_bucket_name()

        assert out == "ssb--data-produkt-testb"

    def test_both_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "testa-testb")
        monkeypatch.setenv("DAPLA_ENVIRONMENT", "testc")
        out = get_bucket_name()

        assert out == "ssb-testa-data-produkt-testc"


class TestGetDaplaEnvironment:
    def test_env_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DAPLA_ENVIRONMENT", False)
        out = get_dapla_environment()

        assert out == ""

    def test_env_set_upper_case(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_ENVIRONMENT", "TEST")
        out = get_dapla_environment()

        assert out == "test"

    def test_env_set_lower_case(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_ENVIRONMENT", "test")
        out = get_dapla_environment()

        assert out == "test"


class TestGetKvekkHost:
    def test_keeps_hyphens_in_team_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "dapla-ffunk-developers")
        out = get_kvekk_host()

        assert out == "dapla-ffunk.kvekk.svc.cluster.local"


class TestGetKvekkToken:
    def test_requests_kvekk_audience(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = MagicMock()
        client.return_value.fetch_personal_token.return_value = "tok"
        monkeypatch.setattr("ssb_parquedit.functions.AuthClient", client)

        assert get_kvekk_token() == "tok"
        client.return_value.fetch_personal_token.assert_called_once_with(
            audiences=["kvekk"]
        )


class TestCreateConfig:
    @pytest.mark.parametrize("environment", ["test", "prod"])
    def test_environment_test_and_prod(
        self, monkeypatch: pytest.MonkeyPatch, environment: str
    ) -> None:
        monkeypatch.setenv("DAPLA_ENVIRONMENT", environment)
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "dapla-ffunk-developers")
        out = create_config()

        assert out == {
            "host": "dapla-ffunk.kvekk.svc.cluster.local",
            "data_path": f"gs://ssb-dapla-ffunk-data-produkt-{environment}/.parquedit_data",
            "catalog_name": "dapla_ffunk",
            "metadata_schema": "team_dapla_ffunk",
        }

    def test_environment_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DAPLA_ENVIRONMENT", False)
        monkeypatch.setenv("DAPLA_GROUP_CONTEXT", "dapla-ffunk-developers")
        out = create_config()

        assert out["host"] == "dapla-ffunk.kvekk.svc.cluster.local"
        assert out["metadata_schema"] == "dapla_ffunk"


class TestGetDaplaUser:
    def test_env_var_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DAPLA_USER", False)
        out = get_dapla_user()

        assert out == ""

    def test_env_var_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAPLA_USER", "test")
        out = get_dapla_user()

        assert out == "test"
