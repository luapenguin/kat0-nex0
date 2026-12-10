// SPDX-License-Identifier: AGPL-3.0-only

//! Translation between `kat0-nex0`'s [`UnifiedCatalog`] and official ACP v1
//! `SessionConfigOption` selectors (`model` and `reasoning`).

use std::collections::BTreeMap;

use agent_client_protocol::v1::schema::{
    SessionConfigGroupId, SessionConfigId, SessionConfigOption, SessionConfigOptionCategory,
    SessionConfigSelectGroup, SessionConfigSelectOption, SessionConfigSelectOptions,
    SessionConfigValueId,
};
use kat0_nex0_core::runtime::ModelDescriptor;
use kat0_nex0_runtimes::UnifiedCatalog;

/// Config option ID used for unified multi-runtime model selection.
pub(crate) const CONFIG_ID_MODEL: &str = "model";
/// Config option ID used for reasoning / thinking effort selection.
pub(crate) const CONFIG_ID_REASONING: &str = "reasoning";

/// Selected runtime/model/reasoning state for a single logical ACP session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionSelection {
    /// Selected model descriptor (if at least one model was discovered).
    pub(crate) model: Option<ModelDescriptor>,
    /// Selected reasoning option identifier for the current model.
    pub(crate) reasoning: Option<String>,
}

impl SessionSelection {
    /// Chooses an initial model preferring `default_agent`, falling back to
    /// the first discovered model across all available runtimes.
    #[must_use]
    pub(crate) fn initial(catalog: &UnifiedCatalog, default_agent: &str) -> Self {
        let models = catalog.all_models();
        let preferred = models
            .iter()
            .find(|m| m.runtime_id.as_str() == default_agent)
            .or_else(|| models.first())
            .cloned();
        let reasoning = preferred.as_ref().and_then(default_reasoning_for);
        Self {
            model: preferred,
            reasoning,
        }
    }

    /// Applies a validated `session/set_config_option` mutation, returning an
    /// error message when `config_id` or `value` is unknown/disallowed.
    pub(crate) fn apply(
        &mut self,
        catalog: &UnifiedCatalog,
        config_id: &str,
        value: &str,
    ) -> Result<(), String> {
        match config_id {
            CONFIG_ID_MODEL => {
                let Some(found) = catalog.find_qualified(value) else {
                    return Err(format!("unknown or unavailable model '{value}'"));
                };
                // Preserve compatible reasoning option if present; otherwise pick model default.
                let next_reasoning = self
                    .reasoning
                    .as_deref()
                    .filter(|curr| found.reasoning_options.iter().any(|opt| opt.id == *curr))
                    .map(str::to_owned)
                    .or_else(|| default_reasoning_for(&found));
                self.model = Some(found);
                self.reasoning = next_reasoning;
                Ok(())
            }
            CONFIG_ID_REASONING => {
                let Some(model) = &self.model else {
                    return Err("no active model selected for reasoning option".to_owned());
                };
                if !model.reasoning_options.iter().any(|opt| opt.id == value) {
                    return Err(format!(
                        "reasoning option '{value}' is not supported by '{}'",
                        model.qualified_id()
                    ));
                }
                self.reasoning = Some(value.to_owned());
                Ok(())
            }
            other => Err(format!("unknown configId '{other}'")),
        }
    }
}

fn default_reasoning_for(model: &ModelDescriptor) -> Option<String> {
    model
        .default_reasoning
        .clone()
        .or_else(|| model.reasoning_options.first().map(|o| o.id.clone()))
}

/// Builds official ACP v1 `configOptions` advertising all discovered models
/// grouped by `<Provider> · <Runtime>` plus reasoning options when supported.
#[must_use]
pub(crate) fn build_config_options(
    catalog: &UnifiedCatalog,
    selection: &SessionSelection,
) -> Vec<SessionConfigOption> {
    let mut options = Vec::new();

    if let Some(current_model) = &selection.model {
        let mut grouped: BTreeMap<String, Vec<SessionConfigSelectOption>> = BTreeMap::new();
        for model in catalog.all_models() {
            let group_label = format!(
                "{} · {}",
                model.provider,
                capitalize_runtime(model.runtime_id.as_str())
            );
            let select_opt = SessionConfigSelectOption::new(
                SessionConfigValueId::new(model.qualified_id()),
                model.display_name.clone(),
            )
            .description(format!(
                "{} via {}",
                model.model_id,
                model.runtime_id.as_str()
            ));
            grouped.entry(group_label).or_default().push(select_opt);
        }

        let groups: Vec<SessionConfigSelectGroup> = grouped
            .into_iter()
            .map(|(label, opts)| {
                let group_id = label.to_ascii_lowercase().replace([' ', '·'], "_");
                SessionConfigSelectGroup::new(SessionConfigGroupId::new(group_id), label, opts)
            })
            .collect();

        let model_opt = SessionConfigOption::select(
            SessionConfigId::new(CONFIG_ID_MODEL),
            "Model",
            SessionConfigValueId::new(current_model.qualified_id()),
            SessionConfigSelectOptions::Grouped(groups),
        )
        .description("Select provider, runtime, and model")
        .category(SessionConfigOptionCategory::Model);
        options.push(model_opt);

        if !current_model.reasoning_options.is_empty()
            && let Some(current_reasoning) = &selection.reasoning
        {
            let reasoning_items: Vec<SessionConfigSelectOption> = current_model
                .reasoning_options
                .iter()
                .map(|opt| {
                    let mut item = SessionConfigSelectOption::new(
                        SessionConfigValueId::new(opt.id.clone()),
                        opt.label.clone(),
                    );
                    if let Some(desc) = &opt.description {
                        item = item.description(desc.clone());
                    }
                    item
                })
                .collect();

            let reasoning_opt = SessionConfigOption::select(
                SessionConfigId::new(CONFIG_ID_REASONING),
                "Reasoning",
                SessionConfigValueId::new(current_reasoning.clone()),
                SessionConfigSelectOptions::Ungrouped(reasoning_items),
            )
            .description("Reasoning effort for the active model")
            .category(SessionConfigOptionCategory::ThoughtLevel);
            options.push(reasoning_opt);
        }
    }

    options
}

fn capitalize_runtime(raw: &str) -> String {
    let mut chars = raw.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
    }
}
