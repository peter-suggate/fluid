/**
 * Typed config schemas for game plugins: each default's type is the setting's type (number, string or boolean);
 * numbers take optional bounds, strings optional choices. Unknown keys and wrong types are refused, never coerced.
 */
import type { ConfigSchema, EditorMetadata, InteractionControl, JsonObject, JsonValue } from "../../interaction/contracts";

export interface SettingRule { readonly min?: number; readonly max?: number; readonly choices?: readonly string[]; readonly maxLength?: number }

export function gameSchema(defaults: Readonly<Record<string, number | string | boolean>>, rules: Readonly<Record<string, SettingRule>> = {}): ConfigSchema {
  return { version: 1, defaults: defaults as JsonObject, validate: (value: JsonObject) => {
    const errors = Object.keys(value).filter(key => !(key in defaults)).map(key => `Unknown setting ${key}`);
    for (const [key, initial] of Object.entries(defaults)) {
      const v: JsonValue | undefined = value[key], rule = rules[key] ?? {};
      if (typeof initial === "number") {
        const [low, high] = [rule.min ?? -1e6, rule.max ?? 1e6];
        if (typeof v !== "number" || !Number.isFinite(v) || v < low || v > high) errors.push(`${key} must be a number in [${low}, ${high}]`);
      } else if (typeof initial === "string") {
        if (typeof v !== "string" || v.length > (rule.maxLength ?? 400)) errors.push(`${key} must be a string of at most ${rule.maxLength ?? 400} characters`);
        else if (rule.choices && !rule.choices.includes(v)) errors.push(`${key} must be one of ${rule.choices.join(", ")}`);
      } else if (typeof v !== "boolean") errors.push(`${key} must be true or false`);
    }
    return errors;
  } };
}

/** Editor metadata for a game plugin: number settings get number controls, string choices get choice controls. */
export function gameEditor(label: string, group: string, order: number, schema: ConfigSchema, rules: Readonly<Record<string, SettingRule>> = {},
  impact: "live" | "rebuild" | "reset" = "reset"): EditorMetadata {
  const controls: InteractionControl[] = [];
  for (const [setting, initial] of Object.entries(schema.defaults)) {
    if (typeof initial === "number") controls.push({ id: setting, setting, label: setting, kind: "number", update: impact, ...(rules[setting]?.min !== undefined ? { min: rules[setting]!.min } : {}), ...(rules[setting]?.max !== undefined ? { max: rules[setting]!.max } : {}) });
    else if (typeof initial === "boolean") controls.push({ id: setting, setting, label: setting, kind: "toggle", update: impact });
    else if (rules[setting]?.choices) controls.push({ id: setting, setting, label: setting, kind: "choice", update: impact, options: rules[setting]!.choices!.map(value => ({ value, label: value })) });
  }
  return { label, hint: label, icon: "M4 4h16v16H4z", group, order, controls };
}

export const str = (config: JsonObject, key: string) => config[key] as string;
export const num = (config: JsonObject, key: string) => config[key] as number;
