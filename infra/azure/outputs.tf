output "url" {
  description = "Public URL of the API. Open /docs on a phone."
  value       = "https://${azurerm_container_app.api.ingress[0].fqdn}"
}

output "openai_endpoint" {
  description = "AZURE_OPENAI_ENDPOINT for evaluation runs from the laptop."
  value       = azurerm_cognitive_account.openai.endpoint
}
output "content_safety_endpoint" {
  description = "CONTENT_SAFETY_ENDPOINT for guardrail runs from the laptop."
  value       = azurerm_cognitive_account.content_safety.endpoint
}
