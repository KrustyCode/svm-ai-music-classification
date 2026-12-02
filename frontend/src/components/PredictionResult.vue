<script setup lang="ts">
import { computed } from 'vue'
import ClassIcon from './ClassIcon.vue'
import UseWarning from './UseWarning.vue'
import { CLASS_BY_ID } from '@/constants/labels'
import type { Prediction } from '@/constants/api'

const props = defineProps<{ prediction: Prediction }>()

const classInfo = computed(() => CLASS_BY_ID[props.prediction.label])
const seconds = computed(() => (props.prediction.processing_ms / 1000).toFixed(2))
</script>

<template>
    <!-- The warning stays next to the result (below it on narrow screens) -->
    <div class="w-full grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div class="bg-emerald-50 px-4 py-6 flex flex-col gap-2 rounded-lg border border-emerald-500">
            <h3 class="text-xs font-medium text-emerald-800">CLASSIFICATION</h3>
            <div class="flex items-center gap-3">
                <ClassIcon :id="classInfo.id" class="size-8 shrink-0 text-emerald-800" />
                <p class="text-4xl font-bold">{{ classInfo.name }}</p>
            </div>
            <p>{{ classInfo.description }}</p>
            <div class="w-full h-px bg-gray-300 mt-auto"></div>
            <p class="text-xs text-gray-600">
                First {{ prediction.analysed_seconds }} seconds analyzed · {{ seconds }} s
            </p>
        </div>
        <UseWarning />
    </div>
</template>
