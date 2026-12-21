import QtQuick
import QtQuick.Controls
import Qt.labs.platform as Labs
import ".."

// Models + experiments dialogs — remove confirm, wizard file pickers, errors.
Item {
    id: root

    Connections {
        target: modelsCtl
        function onErrorOccurred(msg) { app.notify("Models", msg) }
        function onRemoveRequested(id) {
            removeDialog.itemName = id
            removeDialog.open()
        }
    }
    Connections {
        target: experimentsCtl
        function onErrorOccurred(msg) { app.notify("Experiments", msg) }
        function onNotifyRequested(title, body) { app.notify(title, body) }
    }

    ConfirmDialog {
        id: removeDialog
        dialogTitle: "Remove model"
        message: "Remove " + itemName + " from disk? This cannot be undone."
        dangerText: "Remove"
        onConfirmed: modelsCtl.confirmRemove()
    }

}
