package com.fitroom.app

import android.content.Context
import com.fitroom.app.data.GarmentRepository
import com.fitroom.app.data.LookRepository
import com.fitroom.app.data.SettingsRepository
import com.fitroom.app.data.db.FitroomDatabase
import com.fitroom.app.garments.GarmentImporter
import com.fitroom.app.garments.StarterCatalog
import com.fitroom.app.hd.HdTryOnClient
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob

/** Manual dependency container; one instance per process. */
class AppContainer(val context: Context) {
    val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val db by lazy { FitroomDatabase.create(context) }
    val garments by lazy { GarmentRepository(db.garments(), db.looks()) }
    val looks by lazy { LookRepository(db.looks()) }
    val settings by lazy { SettingsRepository(context) }
    val importer by lazy { GarmentImporter(context) }
    val hdClient by lazy { HdTryOnClient() }
    val starterCatalog by lazy { StarterCatalog(context, garments) }
}
