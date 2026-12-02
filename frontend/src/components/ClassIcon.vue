<script setup lang="ts">
import type { ClassId } from '@/constants/labels'

defineProps<{ id: ClassId }>()
</script>

<template>
    <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        stroke-width="1.8"
        stroke-linecap="round"
        stroke-linejoin="round"
        aria-hidden="true"
    >
        <!-- chip -->
        <template v-if="id === 'AI'">
            <rect x="6" y="6" width="12" height="12" rx="2" />
            <path d="M10 10h4v4h-4zM9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" />
        </template>
        <!-- person -->
        <template v-else>
            <circle cx="12" cy="8" r="4" />
            <path d="M4 21a8 8 0 0 1 16 0" />
        </template>
    </svg>
</template>
