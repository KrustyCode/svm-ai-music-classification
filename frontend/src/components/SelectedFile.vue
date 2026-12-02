<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{ file: File }>()
const emit = defineEmits<{
    remove: []
    change: []
}>()

const extension = computed(() => props.file.name.split('.').pop()?.toUpperCase() ?? '')

const size = computed(() => {
    const kb = props.file.size / 1024
    // Two decimals for MB, so a file just over the limit does not read "10 MB"
    return kb < 1024 ? `${Math.ceil(kb)} KB` : `${(kb / 1024).toFixed(2)} MB`
})
</script>

<template>
  <div class="w-full flex items-center gap-3 px-4 py-2 bg-mist-100 border-2 rounded-lg border-gray-400">
    <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        stroke-width="1.6"
        stroke-linecap="round"
        class="size-7 text-emerald-700 flex-none"
        aria-hidden="true"
    >
        <path d="M4 12h1M8 8v8M12 5v14M16 9v6M20 11v2" />
    </svg>

    <div class="flex-1 min-w-0 flex flex-col gap-0.5">
      <span class="truncate" :title="file.name">{{ file.name }}</span>
      <span class="text-xs">{{ size }} · {{ extension }}</span>
    </div>

    <button type="button" class="flex-none underline p-2 text-emerald-700 cursor-pointer" @click="emit('change')">Change</button>
    <button type="button" class="flex-none p-2 cursor-pointer" aria-label="Remove file" @click="emit('remove')">
        <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            stroke-width="2"
            stroke-linecap="round"
            class="size-5"
            aria-hidden="true"
        >
            <path d="M6 6l12 12M18 6L6 18" />
        </svg>
    </button>
  </div>
</template>
