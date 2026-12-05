variable "subscription_id" {
  description = "Azure subscription ID (az account show --query id -o tsv)."
  type        = string
}

variable "name" {
  description = "Prefix for every resource name: lowercase letters, digits and hyphens."
  type        = string
  default     = "rag-insurance"
}

variable "location" {
  description = "Azure region. Sweden Central serves the gpt-5 models."
  type        = string
  default     = "swedencentral"
}

variable "image" {
  description = "Container image without tag. CI pushes it to GitHub Container Registry."
  type        = string
  default     = "ghcr.io/alemarin80/rag-insurance"
}

variable "image_tag" {
  description = "Image tag to run: a commit SHA from CI, or latest."
  type        = string
  default     = "latest"
}

variable "database_url" {
  description = "Postgres connection string with pgvector (Neon), including sslmode=require."
  type        = string
  sensitive   = true
}

variable "gemini_api_key" {
  description = "Gemini key for the query embeddings (free tier)."
  type        = string
  sensitive   = true
}

variable "api_keys" {
  description = "Keys that may call /ask and /ask/agent (X-API-Key header)."
  type        = list(string)
  sensitive   = true
}

variable "daily_limit" {
  description = "Questions per day for all keys together."
  type        = number
  default     = 100
}

variable "rate_per_minute" {
  description = "Questions per minute per key."
  type        = number
  default     = 10
}

variable "model_name" {
  description = "Model and deployment name for Azure OpenAI."
  type        = string
  default     = "gpt-5.4-mini"
}

variable "model_version" {
  description = "Version of the Azure OpenAI model."
  type        = string
  default     = "2026-03-17"
}

variable "deployment_sku" {
  description = "Azure OpenAI deployment SKU; DataZoneStandard in Sweden Central keeps model processing in the EU data zone."
  type        = string
  default     = "DataZoneStandard"
}

variable "deployment_capacity" {
  description = "Deployment quota in thousands of tokens per minute."
  type        = number
  default     = 50
}

variable "monthly_budget" {
  description = "Monthly budget in USD for the resource group; alert emails at 80% and 100%."
  type        = number
  default     = 5
}

variable "budget_start" {
  description = "First day of the first budget month (must be the first of a month)."
  type        = string
  default     = "2026-12-01T00:00:00Z"
}

variable "alert_email" {
  description = "Email for the budget alerts."
  type        = string
}
