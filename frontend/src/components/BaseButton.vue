<script setup lang="ts">
defineProps<{ label: string; disabled?: boolean }>()
</script>

<template>
    <button
        type="button"
        :disabled="disabled"
        class="font-bold rounded-lg w-full h-12 disabled:bg-gray-300 disabled:text-gray-600 enabled:bg-emerald-800 enabled:hover:bg-emerald-700 enabled:cursor-pointer enabled:text-gray-100"
    >{{ label }}</button>
</template>
