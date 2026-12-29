import QtQuick
import "../components"
import "../components/models"

Item {
    id: page

    // -- browse view ------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: !modelsCtl.detailVisible
        ModelsBrowse { anchors.fill: parent }
    }

    // -- detail view --------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: modelsCtl.detailVisible
        ModelDetail { anchors.fill: parent }
    }
}
