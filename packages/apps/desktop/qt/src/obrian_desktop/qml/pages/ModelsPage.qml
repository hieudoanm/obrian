import QtQuick
import "../components"
import "../components/models"

Item {
    id: page

    // -- browse view ------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: !modelsCtl.detailVisible
        ModelsBrowse {}
    }

    // -- detail view --------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: modelsCtl.detailVisible
        ModelDetail {}
    }
}
