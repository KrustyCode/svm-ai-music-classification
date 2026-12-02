<script setup lang="ts">
import ClassIcon from './ClassIcon.vue'
import type { ClassInfo } from '@/constants/labels'

defineProps<{ classes: readonly ClassInfo[] }>()
</script>

<template>
  <div class="grid grid-cols-2 gap-3 w-full">
    <div
      v-for="item in classes"
      :key="item.id"
      class="border-2 border-gray-200 rounded-lg p-3 flex flex-col gap-1"
    >
      <div class="flex items-center gap-2">
        <ClassIcon :id="item.id" class="size-5 text-emerald-800" />
        <span class="text-xl">{{ item.name }}</span>
      </div>
      <span class="text-xs text-gray-600">{{ item.description }}</span>
    </div>
  </div>
</template>
