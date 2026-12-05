# GitHub Actions can update the API app, not the database, model, or subscription.
resource "azurerm_user_assigned_identity" "github_deploy" {
  name                = "${var.name}-github-deploy"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
}

resource "azurerm_federated_identity_credential" "github_main" {
  name                      = "github-main"
  user_assigned_identity_id = azurerm_user_assigned_identity.github_deploy.id
  audience                  = ["api://AzureADTokenExchange"]
  issuer                    = "https://token.actions.githubusercontent.com"
  # GitHub's immutable subject includes both the owner ID and repository ID.
  subject = "repo:alemarin80@351466071/rag-insurance@1471772882:ref:refs/heads/main"
}

resource "azurerm_role_definition" "github_deploy" {
  name        = "${var.name} GitHub deploy"
  scope       = azurerm_resource_group.rg.id
  description = "Read and update the insurance API Container App."

  permissions {
    actions = ["Microsoft.App/containerApps/read", "Microsoft.App/containerApps/write"]
  }

  assignable_scopes = [azurerm_resource_group.rg.id]
}

resource "azurerm_role_assignment" "github_deploy" {
  scope              = azurerm_container_app.api.id
  role_definition_id = azurerm_role_definition.github_deploy.role_definition_resource_id
  principal_id       = azurerm_user_assigned_identity.github_deploy.principal_id
}

output "github_deploy_client_id" {
  description = "GitHub repository variable AZURE_DEPLOY_CLIENT_ID (not a secret)."
  value       = azurerm_user_assigned_identity.github_deploy.client_id
}