import logging
import os

from dapla_auth_client import AuthClient

logger = logging.getLogger(__name__)


def get_dapla_group() -> str:
    """Retrieves the Dapla group context from environment variables.

    Returns:
        str: The value of DAPLA_GROUP_CONTEXT, or an empty string if not set.
    """
    dapla_group: str = os.getenv("DAPLA_GROUP_CONTEXT", "")

    return dapla_group


def get_team_name() -> str:
    """Extracts the team name from the Dapla group context environment variable.

    Reads the DAPLA_GROUP_CONTEXT environment variable and extracts the team name
    by removing everything after the last '-'.
    For example, 'dapla-ffunk-developers' becomes 'dapla-ffunk'.

    Returns:
        str: The extracted team name.
    """
    s = get_dapla_group()
    team_name: str = s[: s.rfind("-")]

    return team_name


def get_bucket_name() -> str:
    """Builds a GCS bucket name based on environment variables.

    Constructs the bucket name using the team name from DAPLA_GROUP_CONTEXT
    and the DAPLA_ENVIRONMENT variable, following the format:
    ssb-{team_name}-data-produkt-{environment}.

    Returns:
        str: The constructed bucket name.
    """
    team_name: str = get_team_name()
    environment: str = get_dapla_environment()
    bucket_name: str = f"ssb-{team_name}-data-produkt-{environment}"

    return bucket_name


def get_dapla_environment() -> str:
    """Retrieves the Dapla environment from environment variables.

    Returns:
        str: The value of DAPLA_ENVIRONMENT in lowercase, or an empty string if not set.
    """
    environment: str = os.getenv("DAPLA_ENVIRONMENT", "").lower()
    return environment


def get_kvekk_host() -> str:
    """Builds the hostname of the team's kvekk (Quack) catalog server.

    Returns:
        str: The hostname in the format ``{team_name}.kvekk.svc.cluster.local``,
        where team_name keeps its hyphens (e.g. ``dapla-ffunk``).
    """
    return f"{get_team_name()}.kvekk.svc.cluster.local"


def get_kvekk_token() -> str:
    """Fetches a personal token for authenticating against the kvekk server.

    Returns:
        str: A Keycloak token for the current user with the ``kvekk`` audience.
    """
    token: str = AuthClient().fetch_personal_token(audiences=["kvekk"])
    return token


def create_config() -> dict[str, str]:
    """Create a default database configuration dictionary.

    Generates configuration values dynamically by querying the current
    Dapla group, bucket name, and team name from the environment.

    Returns:
        dict[str, str]: A dictionary containing the following keys:
            - host: Hostname of the team's kvekk (Quack) catalog server.
            - data_path: The GCS path used for temporary parquedit data.
            - catalog_name: The catalog name derived from the team name.
            - metadata_schema: The metadata schema derived from the team name.

    """
    environment: str = get_dapla_environment()
    team_name: str = get_team_name().replace("-", "_")

    if environment in ("prod", "test"):
        metadata_schema = f"team_{team_name}"
    else:
        # Any other (e.g. local/dev) environment.
        metadata_schema = team_name

    config = {
        "host": get_kvekk_host(),
        "data_path": f"gs://{get_bucket_name()}/.parquedit_data",
        "catalog_name": team_name,
        "metadata_schema": metadata_schema,
    }

    logger.debug(
        "Resolved config for environment '%s': catalog='%s', metadata_schema='%s'",
        environment or "dev",
        config["catalog_name"],
        config["metadata_schema"],
    )
    return config


def get_dapla_user() -> str:
    """Retrieve the Dapla user from the environment variable.

    Returns:
        str: The value of the DAPLA_USER environment variable,
             or None if the variable is not set.
    """
    dapla_user: str = os.getenv("DAPLA_USER", "")
    return dapla_user
