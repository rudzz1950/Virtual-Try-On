package com.fitroom.app.ui

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Checkroom
import androidx.compose.material.icons.filled.Collections
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Person
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.navigation.NavHostController
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.fitroom.app.AppContainer
import com.fitroom.app.ui.closet.ClosetScreen
import com.fitroom.app.ui.closet.ClosetViewModel
import com.fitroom.app.ui.closet.ImportScreen
import com.fitroom.app.ui.closet.ImportViewModel
import com.fitroom.app.ui.home.HomeScreen
import com.fitroom.app.ui.home.HomeViewModel
import com.fitroom.app.ui.looks.LooksScreen
import com.fitroom.app.ui.looks.LooksViewModel
import com.fitroom.app.ui.onboarding.OnboardingScreen
import com.fitroom.app.ui.onboarding.QuizViewModel
import com.fitroom.app.ui.profile.ProfileScreen
import com.fitroom.app.ui.profile.ProfileViewModel
import com.fitroom.app.ui.theme.FitroomTheme
import com.fitroom.app.ui.tryon.TryOnScreen
import com.fitroom.app.ui.tryon.TryOnViewModel

private object Routes {
    const val ONBOARDING = "onboarding"
    const val HOME = "home"
    const val CLOSET = "closet"
    const val IMPORT = "import"
    const val LOOKS = "looks"
    const val PROFILE = "profile"
    const val TRYON = "tryon?top={top}&bottom={bottom}"
    fun tryOn(top: String?, bottom: String?) = "tryon?top=${top.orEmpty()}&bottom=${bottom.orEmpty()}"
}

private data class Tab(val route: String, val label: String, val icon: ImageVector)

private val tabs = listOf(
    Tab(Routes.HOME, "Looks", Icons.Filled.Home),
    Tab(Routes.CLOSET, "Closet", Icons.Filled.Checkroom),
    Tab("tryon", "Try on", Icons.Filled.Videocam),
    Tab(Routes.LOOKS, "Saved", Icons.Filled.Collections),
    Tab(Routes.PROFILE, "Profile", Icons.Filled.Person),
)

@Composable
fun FitroomRoot(container: AppContainer) {
    FitroomTheme {
        Surface(Modifier.fillMaxSize()) {
            val onboarded by container.settings.onboarded.collectAsState(initial = null)
            // Decide the start screen once; later changes (finishing the quiz) navigate instead.
            var startOnboarding by remember { mutableStateOf<Boolean?>(null) }
            if (startOnboarding == null && onboarded != null) startOnboarding = onboarded == false
            when (val start = startOnboarding) {
                null -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) { CircularProgressIndicator() }
                else -> AppNav(container, startOnboarding = start)
            }
        }
    }
}

@Composable
private fun AppNav(c: AppContainer, startOnboarding: Boolean) {
    val nav = rememberNavController()
    val entry by nav.currentBackStackEntryAsState()
    val route = entry?.destination?.route
    val showBar = route in setOf(Routes.HOME, Routes.CLOSET, Routes.LOOKS, Routes.PROFILE)

    Scaffold(bottomBar = {
        if (showBar) NavigationBar {
            tabs.forEach { t ->
                NavigationBarItem(
                    selected = route == t.route,
                    onClick = { if (t.route == "tryon") nav.navigate(Routes.tryOn(null, null)) else nav.switchTab(t.route) },
                    icon = { Icon(t.icon, null) },
                    label = { Text(t.label) },
                )
            }
        }
    }) { padding ->
        NavHost(nav, startDestination = if (startOnboarding) Routes.ONBOARDING else Routes.HOME) {
            composable(Routes.ONBOARDING) {
                OnboardingScreen(appViewModel { QuizViewModel(c.settings) }) {
                    nav.navigate(Routes.HOME) { popUpTo(0) }
                }
            }
            composable(Routes.HOME) {
                HomeScreen(appViewModel { HomeViewModel(c) }, onTryOutfit = { t, b -> nav.navigate(Routes.tryOn(t, b)) },
                    onAddGarment = { nav.navigate(Routes.IMPORT) }, contentPadding = padding)
            }
            composable(Routes.CLOSET) {
                ClosetScreen(appViewModel { ClosetViewModel(c) }, onAdd = { nav.navigate(Routes.IMPORT) },
                    onTry = { g -> nav.navigate(if (g.isTop) Routes.tryOn(g.id, null) else Routes.tryOn(null, g.id)) }, contentPadding = padding)
            }
            composable(Routes.IMPORT) {
                ImportScreen(appViewModel { ImportViewModel(c) }) { nav.popBackStack() }
            }
            composable(
                Routes.TRYON,
                arguments = listOf(
                    navArgument("top") { type = NavType.StringType; defaultValue = "" },
                    navArgument("bottom") { type = NavType.StringType; defaultValue = "" },
                ),
            ) { e ->
                val top = e.arguments?.getString("top")?.takeIf { it.isNotEmpty() }
                val bottom = e.arguments?.getString("bottom")?.takeIf { it.isNotEmpty() }
                TryOnScreen(appViewModel(key = "tryon-$top-$bottom") { TryOnViewModel(c, top, bottom) },
                    onBack = { nav.popBackStack() }, onOpenSettings = { nav.navigate(Routes.PROFILE) })
            }
            composable(Routes.LOOKS) {
                LooksScreen(appViewModel { LooksViewModel(c) }, onTryAgain = { t, b -> nav.navigate(Routes.tryOn(t, b)) }, contentPadding = padding)
            }
            composable(Routes.PROFILE) {
                ProfileScreen(appViewModel { ProfileViewModel(c) }, onRetakeQuiz = { nav.navigate(Routes.ONBOARDING) }, contentPadding = padding)
            }
        }
    }
}

private fun NavHostController.switchTab(route: String) = navigate(route) {
    popUpTo(graph.startDestinationId) { saveState = true }
    launchSingleTop = true
    restoreState = true
}
