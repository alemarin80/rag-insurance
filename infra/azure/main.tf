# Step 17: the API in Azure Container Apps, answers from Azure OpenAI, data in Postgres on Neon.
# The app reaches Azure OpenAI with its managed identity: there is no model key anywhere.

data "azurerm_client_config" "current" {}

resource "random_string" "suffix" {
  length  = 5
  upper   = false
  special = false
}

resource "azurerm_resource_group" "rg" {
  name     = var.name
  location = var.location
}

resource "azurerm_log_analytics_workspace" "logs" {
  name                = "${var.name}-logs"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
}

# --- Azure OpenAI ---

resource "azurerm_cognitive_account" "openai" {
  name                  = "${var.name}-openai-${random_string.suffix.result}"
  custom_subdomain_name = "${var.name}-openai-${random_string.suffix.result}"
  location              = azurerm_resource_group.rg.location
  resource_group_name   = azurerm_resource_group.rg.name
  kind                  = "OpenAI"
  sku_name              = "S0"
  local_auth_enabled    = false # no API keys: Entra ID sign-in only
}

resource "azurerm_cognitive_deployment" "gpt5mini" {
  name                 = var.model_name # the deployment name is the LLM_MODEL the app sends
  cognitive_account_id = azurerm_cognitive_account.openai.id
  model {
    format  = "OpenAI"
    name    = var.model_name
    version = var.model_version
  }
  sku {
    name     = var.deployment_sku
    capacity = var.deployment_capacity
  }
}

# Key for the post-deploy check in CI: not counted toward the daily limit, tagged "ci" in the logs.
# Copy it to GitHub once: gh secret set CI_API_KEY --body "$(terraform output -raw ci_api_key)"
resource "random_password" "ci_api_key" {
  length  = 40
  special = false
}

# --- Azure AI Content Safety: harmful-content check on each question ---

resource "azurerm_cognitive_account" "content_safety" {
  name                  = "${var.name}-safety-${random_string.suffix.result}"
  custom_subdomain_name = "${var.name}-safety-${random_string.suffix.result}"
  location              = azurerm_resource_group.rg.location
  resource_group_name   = azurerm_resource_group.rg.name
  kind                  = "ContentSafety"
  sku_name              = "F0"  # free tier: 5,000 text checks a month
  local_auth_enabled    = false # no API keys: Entra ID sign-in only
}

# --- the API ---

resource "azurerm_container_app_environment" "env" {
  name                       = "${var.name}-env"
  location                   = azurerm_resource_group.rg.location
  resource_group_name        = azurerm_resource_group.rg.name
  logs_destination           = "log-analytics"
  log_analytics_workspace_id = azurerm_log_analytics_workspace.logs.id

  workload_profile {
    name                  = "Consumption"
    workload_profile_type = "Consumption"
    minimum_count         = 0
    maximum_count         = 0
  }
}

resource "azurerm_container_app" "api" {
  name                         = "${var.name}-api"
  container_app_environment_id = azurerm_container_app_environment.env.id
  resource_group_name          = azurerm_resource_group.rg.name
  revision_mode                = "Single"
  workload_profile_name        = "Consumption"

  lifecycle {
    # Terraform seeds the image on creation; GitHub Actions owns later releases.
    ignore_changes = [template[0].container[0].image]
  }

  identity {
    type = "SystemAssigned"
  }

  secret {
    name  = "database-url"
    value = var.database_url
  }
  secret {
    name  = "gemini-api-key"
    value = var.gemini_api_key
  }
  secret {
    name  = "api-keys"
    value = join(",", var.api_keys)
  }
  secret {
    name  = "ci-api-keys"
    value = random_password.ci_api_key.result
  }

  ingress {
    external_enabled = true
    target_port      = 8000
    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    min_replicas = 0 # scale to zero when idle: no cost, but a cold start on the next request
    max_replicas = 1

    container {
      name   = "api"
      image  = "${var.image}:${var.image_tag}"
      cpu    = 0.5
      memory = "1Gi"

      env {
        name        = "DATABASE_URL"
        secret_name = "database-url"
      }
      env {
        name        = "GEMINI_API_KEY"
        secret_name = "gemini-api-key"
      }
      env {
        name        = "API_KEYS"
        secret_name = "api-keys"
      }
      env {
        name  = "API_REQUIRE_KEY"
        value = "1"
      }
      env {
        name  = "API_INIT_SCHEMA"
        value = "0"
      }
      env {
        name  = "LLM_PROVIDER"
        value = "azure"
      }
      env {
        name  = "LLM_MODEL"
        value = azurerm_cognitive_deployment.gpt5mini.name
      }
      env {
        name  = "LLM_EFFORT"
        value = "low"
      }
      env {
        name  = "AZURE_OPENAI_ENDPOINT"
        value = azurerm_cognitive_account.openai.endpoint
      }
      env {
        name        = "CI_API_KEYS"
        secret_name = "ci-api-keys"
      }
      env {
        name  = "CONTENT_SAFETY_ENDPOINT"
        value = azurerm_cognitive_account.content_safety.endpoint
      }
      env {
        name  = "GUARD_CLASSIFIER"
        value = "1"
      }
      env {
        name  = "GUARD_PROVIDER"
        value = "azure"
      }
      env {
        name  = "GUARD_MODEL"
        value = var.model_name
      }
      env {
        name  = "GUARD_EFFORT"
        value = "low" # gpt-5.4-mini rejects "minimal"
      }
      env {
        name  = "DAILY_LIMIT"
        value = tostring(var.daily_limit)
      }
      env {
        name  = "RATE_PER_MINUTE"
        value = tostring(var.rate_per_minute)
      }

      liveness_probe {
        transport        = "HTTP"
        port             = 8000
        path             = "/health"
        interval_seconds = 60
      }
    }
  }
}

# --- who may call the model ---

resource "azurerm_role_assignment" "app_openai" {
  scope                = azurerm_cognitive_account.openai.id
  role_definition_name = "Cognitive Services OpenAI User"
  principal_id         = azurerm_container_app.api.identity[0].principal_id
}

# You, signed in with `az login`, for evaluation runs from the laptop.
resource "azurerm_role_assignment" "me_openai" {
  scope                = azurerm_cognitive_account.openai.id
  role_definition_name = "Cognitive Services OpenAI User"
  principal_id         = data.azurerm_client_config.current.object_id
}

resource "azurerm_role_assignment" "app_content_safety" {
  scope                = azurerm_cognitive_account.content_safety.id
  role_definition_name = "Cognitive Services User"
  principal_id         = azurerm_container_app.api.identity[0].principal_id
}

resource "azurerm_role_assignment" "me_content_safety" {
  scope                = azurerm_cognitive_account.content_safety.id
  role_definition_name = "Cognitive Services User"
  principal_id         = data.azurerm_client_config.current.object_id
}

# --- cost alert ---

resource "azurerm_consumption_budget_resource_group" "budget" {
  name              = "${var.name}-budget"
  resource_group_id = azurerm_resource_group.rg.id
  amount            = var.monthly_budget
  time_grain        = "Monthly"

  time_period {
    start_date = var.budget_start
  }

  notification {
    enabled        = true
    threshold      = 80
    operator       = "GreaterThan"
    contact_emails = [var.alert_email]
  }
  notification {
    enabled        = true
    threshold      = 100
    operator       = "GreaterThan"
    contact_emails = [var.alert_email]
  }
}
