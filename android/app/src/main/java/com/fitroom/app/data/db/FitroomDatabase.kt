package com.fitroom.app.data.db

import android.content.Context
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Delete
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.Update
import kotlinx.coroutines.flow.Flow

@Dao
interface GarmentDao {
    @Query("SELECT * FROM garments ORDER BY createdAt DESC")
    fun observeAll(): Flow<List<GarmentEntity>>

    @Query("SELECT * FROM garments WHERE id = :id")
    suspend fun get(id: String): GarmentEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(garment: GarmentEntity)

    @Query("UPDATE garments SET favorite = :favorite WHERE id = :id")
    suspend fun setFavorite(id: String, favorite: Boolean)

    @Query("DELETE FROM garments WHERE id = :id")
    suspend fun delete(id: String)

    @Query("SELECT COUNT(*) FROM garments")
    suspend fun count(): Int
}

@Dao
interface LookDao {
    @Query("SELECT * FROM looks ORDER BY createdAt DESC")
    fun observeAll(): Flow<List<LookEntity>>

    @Insert
    suspend fun insert(look: LookEntity): Long

    @Update
    suspend fun update(look: LookEntity)

    @Query("UPDATE looks SET favorite = :favorite WHERE id = :id")
    suspend fun setFavorite(id: Long, favorite: Boolean)

    @Delete
    suspend fun delete(look: LookEntity)

    @Query("SELECT * FROM looks WHERE topId = :garmentId OR bottomId = :garmentId")
    suspend fun usingGarment(garmentId: String): List<LookEntity>
}

@Database(entities = [GarmentEntity::class, LookEntity::class], version = 1, exportSchema = true)
abstract class FitroomDatabase : RoomDatabase() {
    abstract fun garments(): GarmentDao
    abstract fun looks(): LookDao

    companion object {
        fun create(context: Context): FitroomDatabase =
            Room.databaseBuilder(context, FitroomDatabase::class.java, "fitroom.db").build()
    }
}
