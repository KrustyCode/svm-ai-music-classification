<template>
    <div class="bg-amber-50 border border-amber-300 rounded-lg p-4 flex flex-col gap-2" role="note">
        <div class="flex items-center gap-2">
            <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
                stroke-linejoin="round"
                aria-hidden="true"
                class="size-4 shrink-0 text-yellow-800"
            >
                <path d="M12 3l10 18H2z" />
                <path d="M12 10v5M12 18v.5" />
            </svg>
            <p class="text-yellow-800 text-sm font-medium">Caution</p>
        </div>
        <p class="text-xs text-yellow-800">
            The model always answers "AI" or "Human", even if the audio is not music at all, such as
            birdsong, a river or a chainsaw. The result can be wrong, so double-check when in doubt.
        </p>
    </div>
</template>
