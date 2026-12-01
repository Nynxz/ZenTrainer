<script setup lang="ts">
// The form's sticky summary: what you're about to run, what looks off, and the buttons that start
// it (or save the run being edited).
import { ZenButton, ZenField, ZenInput } from '@nynxz/zenkit-ui'
import { computed, ref } from 'vue'
import { useRouter } from 'vue-router'
import { EngineError, engine, promptText } from '@/api/engine'
import SaveRecipe from '@/components/SaveRecipe.vue'
import { useRunFormContext } from './form'

const router = useRouter()
const saveOpen = ref(false) // where you'd think of it: as you start a run
const { spec, choices, modelMissing, dataset, folderWords, trainsIn, pruneFolderTriggers, opt, epochs, modelLabel, stage0, recipeApplied, editing, retrying, resuming, error, preserveOn } = useRunFormContext()
// Trigger per folder on a dataset with folders: each word a folder trains (not one that's all muted)
const perFolder = computed(() => (spec.dataset.folder_triggers ? folderWords.value.filter((f) => f.trains).map((f) => f.word) : []))
const submitting = ref(false)

/** a run with no sample prompts gets plain ones as it starts, when they'd show anything: not a
 *  slider's or an edit run's (their previews take their own inputs), and only with samples on */
const getsDefaults = () => !spec.slider?.kind && !spec.dataset.edit && !!spec.samples.every

const warnings = computed(() => {
  const w: string[] = []
  const slider = !!spec.slider?.kind
  if (spec.slider?.kind === 'text' && !(spec.slider.positive.trim() && spec.slider.negative.trim())) w.push('A slider needs both ends: Positive and Negative.')
  if (spec.slider?.kind === 'pairs' && !spec.slider.pair_set) w.push("An image slider needs its pairs: pick the other end's picture set.")
  if (!slider && !spec.dataset.trigger && !perFolder.value.length) w.push('No trigger word: the likeness has nothing specific to attach to.')
  if (!slider && !spec.dataset.trigger && !perFolder.value.length && spec.objective.preserve?.trim()) w.push('Preserve classes swaps the trigger for a class word: it needs a trigger word to swap.')
  if (!slider && perFolder.value.length && spec.samples.prompts.length && !spec.samples.prompts.map(promptText).some((p) => perFolder.value.some((word) => p.includes(word))))
    w.push("Sample prompts don't name any folder's trigger word: the samples won't show what each folder learned.")
  const masked = dataset.value?.masked ?? 0
  if (masked && !spec.dataset.masked_loss)
    w.push(`${masked} picture${masked === 1 ? ' has a mask' : 's have masks'}, but Masked training is off: the parts the masks leave out train too.`)
  if (!spec.samples.prompts.length && getsDefaults())
    w.push(perFolder.value.length
      ? `No sample prompts: a portrait of ${perFolder.value.length > 4 ? 'the first four folders' : 'each folder'}, by its trigger word, will be used, so the run has previews.`
      : 'No sample prompts: two plain ones with the trigger will be used, so the run has previews.')
  else if (!spec.samples.prompts.length) w.push('No sample prompts: you will only see the loss curves.')
  else if (!spec.samples.every) w.push('Samples are off (Every 0): only Sample now renders them, so checkpoints get no samples or likeness. Set Every to the save interval.')
  else if (spec.output.save_every && spec.output.save_every % spec.samples.every && !spec.output.keep.startsWith('likeness')) w.push(`Samples every ${spec.samples.every} don't land on the saves every ${spec.output.save_every}: checkpoints get no samples or likeness to compare.`)
  // with a word per folder, the one trigger only trains pictures loose in the dataset folder (a '' folder)
  else if (!slider && spec.dataset.trigger && !(perFolder.value.length && !dataset.value?.folders?.some((f) => !f.name && trainsIn(f))) && !spec.samples.prompts.map(promptText).some((p) => p.includes('[trigger]') || p.includes(spec.dataset.trigger)))
    w.push("Sample prompts don't use [trigger].")
  if (Array.isArray(spec.network.targets) && !spec.network.targets.length) w.push('Layers is Custom with no patterns: no layer would get an adapter.')
  const keep = spec.output.save_every ? spec.output.keep.replace('_new_best', '') : 'all'
  if (keep === 'likeness' && dataset.value && !dataset.value.faces)
    w.push(`Keeping by likeness needs Check faces on for ${dataset.value.folder} (its page: Settings): without it, nothing is scored.`)
  if (keep === 'likeness' && !spec.samples.prompts.length && !getsDefaults())
    w.push('Keeping the best likeness needs sample prompts to score (Samples).')
  if (keep === 'val_loss' && !spec.validation.every) w.push('Keeping the lowest validation loss needs validation on (Advanced training → Validation every).')
  if (opt.value?.id === 'Prodigy' && spec.optim.learning_rate < 0.5) w.push('Prodigy sets its own step size: use LR 1.0.')
  if (opt.value && opt.value.id !== 'Prodigy' && spec.optim.learning_rate >= 0.01) w.push('That LR is very high for this optimizer.')
  const sr = ['Automagic', 'Automagic3', 'Automagic4', 'Lotus'].includes(opt.value?.id ?? '')
  if (opt.value?.id === 'Automagic' && spec.optim.learning_rate > 1e-4) w.push("Automagic's LR is only where each weight starts: use 1e-6 and let it climb.")
  if (opt.value?.id === 'Automagic3' && spec.optim.learning_rate < 2e-5) w.push('Automagic v3 climbs only on a steady trend, which small batches rarely give: from a low start it can stay near it the whole run. Start around 1e-4.')
  if (spec.network.lora_dtype === 'bf16' && !sr) w.push('bf16 LoRA weights lose most small steps with this optimizer: use fp32.')
  if (opt.value && !opt.value.available) w.push(`${opt.value.label} isn't installed (scripts/zt extras optimizers).`)
  const hasLora = (name: string) => {
    const norm = name.replace(/\\/g, '/')
    return (choices.loras ?? []).some((n) => n.replace(/\\/g, '/') === norm)
  }
  if (spec.network.training_adapter && choices.loras != null && !hasLora(spec.network.training_adapter))
    w.push('Training adapter isn’t downloaded yet — download it in Dependencies below before starting.')
  if (spec.network.base_lora && choices.loras != null && !hasLora(spec.network.base_lora))
    w.push('Base LoRA isn’t downloaded yet — download it in Dependencies below before starting.')
  if (epochs.value != null && epochs.value < 3) w.push(`Only ${epochs.value.toFixed(1)} epochs: probably too few steps.`)
  return w
})
const missing = computed(() => {
  const m = spec.model
  if (modelMissing.value) return modelMissing.value === 1 ? 'Download the missing model file' : `Download ${modelMissing.value} model files`
  if (!spec.dataset.folder) return 'Pick a dataset'
  if (m.kind === 'checkpoint' && !m.ckpt_name) return 'Pick a checkpoint'
  if (m.kind === 'split' && !(m.unet_name && m.clip_name && m.clip_type && m.vae_name)) return 'Pick all model parts'
  if (preserveOn.value && !spec.objective.preserve?.split(',').some((w) => w.trim())) return 'Give Preserve classes its class words, or turn it off'
  return null
})

async function saveEdit() {
  if (!editing.value) return
  submitting.value = true
  error.value = null
  try {
    pruneFolderTriggers()
    await engine.editRun(editing.value, spec)
    if (resuming.value) await engine.resume(editing.value)
    router.push(retrying.value || resuming.value ? `/runs/${editing.value}` : '/jobs')
  } catch (e) {
    error.value = String((e as Error).message ?? e)
  } finally {
    submitting.value = false
  }
}

/** a run started with no sample prompts still gets previews (see getsDefaults): two plain ones with
 *  the trigger. Nothing from the dataset: its captions would go into every LoRA's metadata with the spec */
const DEFAULT_PROMPTS = ['[trigger], a close up portrait photo, soft window light', '[trigger] outdoors on a sunny day, candid photo']
function defaultPrompts(): boolean {
  if (spec.samples.prompts.length || !getsDefaults()) return false
  // a word per folder: a portrait of each of the first four, so every class shows how it's coming along
  spec.samples.prompts = perFolder.value.length
    ? perFolder.value.slice(0, 4).map((word) => DEFAULT_PROMPTS[0]!.replace('[trigger]', word))
    : [...DEFAULT_PROMPTS]
  return true
}

async function start(position: 'next' | 'end' = 'next') {
  submitting.value = true
  error.value = null
  let filled = false
  try {
    pruneFolderTriggers()
    filled = defaultPrompts()
    const run = await engine.start(spec, position)
    router.push(`/runs/${run.run_id}`)
  } catch (e) {
    // a start that didn't happen leaves the form as it was: the prompts it filled in carry today's
    // folder words, and a retry after changing one should write them again
    if (filled) spec.samples.prompts = []
    const comfy = e instanceof EngineError ? (e.body as { comfy?: unknown })?.comfy : null
    error.value = comfy ? `${(e as Error).message}\n${JSON.stringify(comfy, null, 2)}` : String((e as Error).message ?? e)
  } finally {
    submitting.value = false
  }
}
</script>

<template>
      <aside class="summary card">
<ZenField label="Run name" stack><ZenInput v-model="spec.name" /></ZenField>
<dl>
  <dt>Model</dt><dd class="ellipsis" :title="modelLabel ?? ''">{{ modelLabel || '–' }}</dd>
  <dt>Dataset</dt><dd>{{ spec.dataset.folder || '–' }}<span v-if="dataset" class="muted"> · {{ dataset.images }} imgs</span></dd>
  <dt>Captions</dt><dd>{{ spec.dataset.caption_mix.length ? spec.dataset.caption_mix.join(' + ') : spec.dataset.caption_set }}</dd>
  <template v-if="spec.slider?.kind === 'text'"><dt>Slider</dt><dd class="ellipsis" :title="`${spec.slider.negative} ⟷ ${spec.slider.positive}`">{{ spec.slider.negative || '…' }} ⟷ {{ spec.slider.positive || '…' }}</dd></template>
  <template v-else-if="spec.slider?.kind === 'pairs'"><dt>Slider</dt><dd>image pairs<span v-if="spec.slider.pair_set" class="muted"> · {{ spec.slider.pair_set }}</span></dd></template>
  <template v-else-if="perFolder.length"><dt>Triggers</dt><dd class="ellipsis" :title="perFolder.join(', ')">{{ perFolder.length }} per folder · {{ perFolder.join(', ') }}</dd></template>
  <template v-else><dt>Trigger</dt><dd>{{ spec.dataset.trigger || '–' }}</dd></template>
  <dt>Steps</dt><dd class="mono">{{ spec.optim.steps }}<span v-if="epochs != null" class="muted"> · {{ epochs.toFixed(1) }} ep</span></dd>
  <dt>Optimizer</dt><dd>{{ opt?.label ?? spec.optim.optimizer }} <span class="mono muted">{{ spec.optim.learning_rate }}</span></dd>
  <dt>Network</dt><dd class="mono">{{ spec.network.algorithm }} r{{ spec.network.rank }}{{ spec.network.algorithm === 'LoKr' && (spec.network.lokr_factor ?? 0) > 0 ? ` · factor ${spec.network.lokr_factor}` : '' }}</dd>
  <dt>Resolution</dt><dd class="mono">{{ stage0 ? `${spec.dataset.stages!.map((st) => st.resolution).join(' → ')} → ${spec.dataset.resolution}` : spec.dataset.resolution }}</dd>
  <dt>Samples</dt><dd>{{ spec.samples.prompts.length }} prompt{{ spec.samples.prompts.length === 1 ? '' : 's' }}{{ spec.samples.every ? ` / ${spec.samples.every} steps` : '' }}</dd>
</dl>
<div v-if="recipeApplied" class="muted small">Recipe: {{ recipeApplied.title }}</div>
<ul v-if="warnings.length" class="warns">
  <li v-for="w in warnings" :key="w"><i class="mdi mdi-alert-outline" /> {{ w }}</li>
</ul>
<div v-if="error" class="err mono">{{ error }}</div>
<template v-if="editing">
  <ZenButton variant="primary" icon="mdi mdi-content-save-outline" block :disabled="submitting || !!missing" :title="missing ?? (resuming ? 'Saves these settings and resumes it from its last state' : retrying ? 'Saves these settings and queues it to run next' : 'Keeps its place in the queue')" @click="saveEdit">
    {{ missing ?? (resuming ? 'Save & resume' : retrying ? 'Save & retry' : 'Save changes') }}
  </ZenButton>
  <ZenButton icon="mdi mdi-close" block @click="router.push('/jobs')">Cancel</ZenButton>
</template>
<template v-else>
  <ZenButton variant="primary" icon="mdi mdi-play" block :disabled="submitting || !!missing" :title="missing ?? 'Starts now, or right after the current run'" @click="start('next')">
    {{ missing ?? 'Start training' }}
  </ZenButton>
  <ZenButton icon="mdi mdi-tray-plus" block :disabled="submitting || !!missing" title="Line it up behind everything queued" @click="start('end')">Add to queue</ZenButton>
</template>
<button class="save-recipe small" title="These settings and this model as one of your recipes, to start from next time" @click="saveOpen = true">
  <i class="mdi mdi-content-save-outline" /> Save as recipe
</button>
<SaveRecipe v-model:open="saveOpen" :spec="spec" />
      </aside>
</template>

<style scoped src="./form.css"></style>
<style scoped>
.save-recipe {
  align-self: center;
  border: none;
  background: none;
  color: var(--zen-muted);
  font: inherit;
  cursor: pointer;
  padding: 2px 4px;
}
.save-recipe:hover {
  color: var(--zen-accent);
}
.summary {
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 16px;
}
dl {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 6px 12px;
  margin: 0;
  font-size: 12px;
}
dt {
  color: var(--zen-muted);
}
dd {
  margin: 0;
}
.warns {
  margin: 0;
  padding: 0;
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 12px;
}
.warns li {
  display: flex;
  gap: 6px;
  color: var(--zen-warn);
}
.err {
  font-size: 11px;
  white-space: pre-wrap;
  color: var(--zen-danger);
}
@media (max-width: 1000px) {
  .summary {
    position: static;
  }
}
</style>
