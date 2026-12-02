<script setup lang="ts">
import { useTemplateRef } from 'vue'
import AudioPreview from './AudioPreview.vue'
import BaseButton from './BaseButton.vue'
import FileDropZone from './FileDropZone.vue'
import PrivacyNote from './PrivacyNote.vue'
import SelectedFile from './SelectedFile.vue'

defineProps<{ busy: boolean }>()
const emit = defineEmits<{ classify: [] }>()

const file = defineModel<File | null>('file', { default: null })
const dropZone = useTemplateRef('dropZone')
</script>

<template>
    <div class="flex flex-col max-w-2xl w-full p-6 h-fit space-y-6 bg-gray-100 rounded-xl border-2 border-gray-400">
        <h2 class="w-full font-bold">Upload audio</h2>
        <FileDropZone v-show="file === null" ref="dropZone" v-model:file="file" />
        <SelectedFile
            v-if="file !== null"
            :file="file"
            @remove="file = null"
            @change="dropZone?.openPicker()"
        />
        <AudioPreview v-if="file !== null" :file="file" />
        <BaseButton
            label="Classify"
            :disabled="file === null || busy"
            @click="emit('classify')"
        />
        <PrivacyNote note-label="Files are only processed during the request. They are never stored." />
    </div>
</template>
