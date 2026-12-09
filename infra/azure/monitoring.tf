# --- monitoring: alerts on the per-question log records, and a saved daily summary ---
# The API logs one content-free JSON record per question ("ask_request", src/api/metrics.py) to the
# Container Apps console log table. Each alert rule runs every 15 minutes over the last hour
# (about $0.50 a month per rule). Traffic from the post-deploy check (source "ci") is left out.

locals {
  ask_records = <<-KQL
    ContainerAppConsoleLogs_CL
    | where Log_s has "ask_request"
    | extend r = parse_json(extract(@"(\{.*\})", 1, Log_s))
    | where tostring(r.source) != "ci"
  KQL
  alerts = {
    errors = {
      description = "3 or more questions failed or were cut off in the last hour."
      query       = "| where tostring(r.outcome) in (\"error\", \"incomplete\") | summarize n = count() | where n >= 3"
    }
    slow = {
      description = "Median answer time over 15 seconds in the last hour (at least 3 questions)."
      query       = "| where tostring(r.outcome) == \"answered\" | summarize n = count(), p50 = percentile(toreal(r.total_ms), 50) | where n >= 3 and p50 > 15000"
    }
    guard-errors = {
      description = "Content Safety or the classifier failed 3 or more times in the last hour; failed checks let questions through."
      query       = "| where isnotempty(tostring(r.content_safety_error)) or isnotempty(tostring(r.classifier_error)) | summarize n = count() | where n >= 3"
    }
    block-spike = {
      description = "More than half of at least 6 questions were blocked in the last hour: an attack or a broken check."
      query       = "| summarize n = count(), blocked = countif(tostring(r.outcome) == \"input_blocked\") | where n >= 6 and blocked * 2 > n"
    }
  }
}

resource "azurerm_monitor_action_group" "email" {
  name                = "${var.name}-alerts"
  resource_group_name = azurerm_resource_group.rg.name
  short_name          = "ragalerts"

  email_receiver {
    name          = "owner"
    email_address = var.alert_email
  }
}

resource "azurerm_monitor_scheduled_query_rules_alert_v2" "api" {
  for_each             = local.alerts
  name                 = "${var.name}-${each.key}"
  resource_group_name  = azurerm_resource_group.rg.name
  location             = azurerm_resource_group.rg.location
  description          = each.value.description
  scopes               = [azurerm_log_analytics_workspace.logs.id]
  severity             = 2
  evaluation_frequency = "PT15M"
  window_duration      = "PT1H"

  criteria {
    query                   = "${local.ask_records}${each.value.query}"
    time_aggregation_method = "Count"
    operator                = "GreaterThan"
    threshold               = 0
  }

  action {
    action_groups = [azurerm_monitor_action_group.email.id]
  }
}

resource "azurerm_log_analytics_saved_search" "daily" {
  name                       = "ask-requests-daily"
  log_analytics_workspace_id = azurerm_log_analytics_workspace.logs.id
  category                   = "rag-insurance"
  display_name               = "Questions per day: outcomes, blocks by layer, time, cost"
  query                      = <<-KQL
    ${local.ask_records}
    | summarize questions = count(),
                answered = countif(tostring(r.outcome) == "answered"),
                refused = countif(tostring(r.outcome) == "refused"),
                blocked_rules = countif(tostring(r.blocked_by) == "rules"),
                blocked_content_safety = countif(tostring(r.blocked_by) == "content_safety"),
                blocked_classifier = countif(tostring(r.blocked_by) == "classifier"),
                errors = countif(tostring(r.outcome) in ("error", "incomplete")),
                guard_errors = countif(isnotempty(tostring(r.content_safety_error)) or isnotempty(tostring(r.classifier_error))),
                p50_ms = percentile(toreal(r.total_ms), 50),
                p95_ms = percentile(toreal(r.total_ms), 95),
                cost_usd = sum(todouble(r.estimated_generation_cost_usd))
      by day = bin(TimeGenerated, 1d)
    | order by day desc
  KQL
}
