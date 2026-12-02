<script setup lang="ts">
import { ref, watch } from 'vue'
import UploadPanel from './UploadPanel.vue'
import ResultPanel from './ResultPanel.vue'
import { predict, ApiError, type ResultState } from '@/constants/api'
import { ERRORS } from '@/constants/errors'

const file = ref<File | null>(null)
const result = ref<ResultState>({ status: 'empty' })

watch(file, () => {
    result.value = { status: 'empty' }
})

async function upload() {
    const sent = file.value
    if (!sent || result.value.status === 'loading') return

    result.value = { status: 'loading' }
    let outcome: ResultState
    try {
        outcome = { status: 'success', prediction: await predict(sent) }
    } catch (e) {
        outcome = { status: 'error', error: e instanceof ApiError ? e.info : ERRORS.UNKNOWN_ERROR }
    }
    // Another file was chosen in the meantime: this result is not about it
    if (file.value === sent) result.value = outcome
}
</script>

<template>
    <div class="flex-1 flex justify-center items-start lg:items-center p-4 md:mx-8 md:p-8">
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-3 w-full max-w-6xl">
            <div class="flex justify-center min-w-0">
                <UploadPanel v-model:file="file" :busy="result.status === 'loading'" @classify="upload" />
            </div>
            <div class="flex justify-center min-w-0">
                <ResultPanel :result="result" />
            </div>
        </div>
    </div>
</template>
