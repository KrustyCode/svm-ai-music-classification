<script setup lang="ts">
import EmptyState from './EmptyState.vue'
import LoadingState from './LoadingState.vue'
import PredictionResult from './PredictionResult.vue'
import ErrorState from './ErrorState.vue'
import type { ResultState } from '@/constants/api'

defineProps<{ result: ResultState }>()
</script>

<template>
    <div class="w-full max-w-2xl flex flex-col p-6 h-fit gap-6 bg-gray-100 rounded-xl border-2 border-gray-400">
        <h2 class="w-full font-bold">Classification result</h2>
        <div aria-live="polite">
            <EmptyState v-if="result.status === 'empty'" />
            <LoadingState v-else-if="result.status === 'loading'" />
            <PredictionResult v-else-if="result.status === 'success'" :prediction="result.prediction" />
            <ErrorState v-else :result="result" />
        </div>
    </div>
</template>
