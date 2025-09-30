from PySide6.QtWidgets import (QWidget, QHBoxLayout, QLabel, QMessageBox, 
                              QInputDialog, QMenu, QDialog, QPushButton, QVBoxLayout)
from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor


class ClickableCardRow(QWidget):
    def __init__(self, card_key, card_data, parent_window):
        super().__init__()
        self.card_key = card_key
        self.card_data = card_data
        self.parent_window = parent_window
        self.card_label = None
        self.type_label = None
        self.hand_label = None
        
        # Enable mouse tracking and set cursor
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
    
    def mousePressEvent(self, event):
        print(f"Mouse pressed on card: {self.card_data['name']}")  # Debug
        if event.button() == Qt.MouseButton.LeftButton:
            self.show_card_menu()
        elif event.button() == Qt.MouseButton.RightButton:
            self.show_card_context_menu(event.globalPosition().toPoint())
        super().mousePressEvent(event)
    
    def show_card_menu(self):
        """Show card action dialog"""
        print(f"Showing menu for card: {self.card_data['name']}")  # Debug
        card_name = self.card_data['name']
        is_manual = self.card_data.get('manual_label', False) or self.card_data.get('manual', False)
        hand_name = self.card_data.get('hand', 'No ROI')
        
        # Create custom dialog with options
        dialog = CardActionDialog(card_name, is_manual, hand_name, self.parent_window)
        
        result = dialog.exec()
        print(f"Dialog result: {result}, action: {dialog.selected_action}")  # Debug
        
        if result == QDialog.DialogCode.Accepted and dialog.selected_action:
            action = dialog.selected_action
            
            if action == "delete":
                self.delete_card()
            elif action == "edit_hand":
                self.edit_card_hand()
            elif action == "edit_name":
                self.edit_card_name()
            elif action == "view_details":
                self.view_card_details()
    
    def show_card_context_menu(self, position):
        """Show right-click context menu"""
        print(f"Showing context menu for card: {self.card_data['name']}")  # Debug
        menu = QMenu(self)
        
        card_name = self.card_data['name']
        is_manual = self.card_data.get('manual_label', False) or self.card_data.get('manual', False)
        
        # Add menu actions
        delete_action = menu.addAction("Delete Card")
        edit_hand_action = menu.addAction("Change Hand Assignment")
        
        edit_name_action = None
        if is_manual:
            edit_name_action = menu.addAction("Edit Card Name")
        
        menu.addSeparator()
        details_action = menu.addAction("View Details")
        
        # Execute menu
        action = menu.exec(position)
        
        if action == delete_action:
            self.delete_card()
        elif action == edit_hand_action:
            self.edit_card_hand()
        elif action == details_action:
            self.view_card_details()
        elif edit_name_action and action == edit_name_action:
            self.edit_card_name()
    
    def delete_card(self):
        """Delete the selected card"""
        print(f"Deleting card: {self.card_data['name']}")  # Debug
        card_name = self.card_data['name']
        is_manual = self.card_data.get('manual_label', False) or self.card_data.get('manual', False)
        
        reply = QMessageBox.question(
            self.parent_window,
            "Delete Card",
            f"Are you sure you want to delete:\n\n"
            f"Card: {card_name}\n"
            f"Type: {'Manual' if is_manual else 'Auto-detected'}\n"
            f"Hand: {self.card_data.get('hand', 'No ROI')}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            try:
                # Remove from persistent cards
                if self.card_key in self.parent_window.persistent_cards:
                    del self.parent_window.persistent_cards[self.card_key]
                    print(f"Removed {card_name} from persistent_cards")
                
                # Update card counter
                if hasattr(self.parent_window, 'cards_counter') and card_name in self.parent_window.cards_counter:
                    self.parent_window.cards_counter[card_name] = max(0, self.parent_window.cards_counter[card_name] - 1)
                    if self.parent_window.cards_counter[card_name] == 0:
                        del self.parent_window.cards_counter[card_name]
                    print(f"Updated card counter for {card_name}")
                
                # Remove from blackjack hand
                hand_name = self.card_data.get('hand')
                if hand_name and hasattr(self.parent_window, 'blackjack_game') and hand_name in self.parent_window.blackjack_game.hands:
                    hand = self.parent_window.blackjack_game.hands[hand_name]
                    for card in hand.cards[:]:
                        if str(card).lower() == card_name.lower():
                            hand.cards.remove(card)
                            print(f"Removed {card_name} from hand {hand_name}")
                            break
                
                # Remove from manual labels if it's a manual card
                if is_manual and hasattr(self.parent_window, 'manual_labels'):
                    original_count = len(self.parent_window.manual_labels)
                    self.parent_window.manual_labels = [
                        label for label in self.parent_window.manual_labels 
                        if label.get('class_name') != card_name
                    ]
                    print(f"Manual labels: {original_count} -> {len(self.parent_window.manual_labels)}")
                
                # Update displays
                if hasattr(self.parent_window, 'update_detected_cards_display'):
                    self.parent_window.update_detected_cards_display()
                if hasattr(self.parent_window, 'update_manual_cards_display'):
                    self.parent_window.update_manual_cards_display()
                
                QMessageBox.information(self.parent_window, "Card Deleted", f"Successfully deleted card: {card_name}")
                
            except Exception as e:
                print(f"Error deleting card: {e}")
                QMessageBox.warning(self.parent_window, "Delete Error", f"Error deleting card: {str(e)}")
    
    def edit_card_hand(self):
        """Edit the hand assignment for the card"""
        print(f"Editing hand for card: {self.card_data['name']}")  # Debug
        card_name = self.card_data['name']
        current_hand = self.card_data.get('hand', 'No ROI')
        
        # Get available hands from ROIs + "No ROI" option
        available_hands = ["No ROI"]
        if hasattr(self.parent_window, 'rois'):
            available_hands.extend([roi['name'] for roi in self.parent_window.rois])
        
        if len(available_hands) <= 1:
            QMessageBox.information(
                self.parent_window,
                "No ROIs Available",
                "No ROIs are configured. Please add ROIs first."
            )
            return
        
        # Let user select new hand
        new_hand, ok = QInputDialog.getItem(
            self.parent_window,
            "Change Hand Assignment",
            f"Select new hand for card '{card_name}':\n\nCurrent: {current_hand}",
            available_hands,
            available_hands.index(current_hand) if current_hand in available_hands else 0,
            False
        )
        
        if ok and new_hand != current_hand:
            try:
                # Remove from old hand
                if (current_hand and current_hand != "No ROI" and 
                    hasattr(self.parent_window, 'blackjack_game') and 
                    current_hand in self.parent_window.blackjack_game.hands):
                    
                    old_hand_obj = self.parent_window.blackjack_game.hands[current_hand]
                    for card in old_hand_obj.cards[:]:
                        if str(card).lower() == card_name.lower():
                            old_hand_obj.cards.remove(card)
                            print(f"Removed {card_name} from old hand {current_hand}")
                            break
                
                # Add to new hand
                if new_hand and new_hand != "No ROI" and hasattr(self.parent_window, 'blackjack_game'):
                    self.parent_window.blackjack_game.add_card_to_hand(new_hand, card_name)
                    print(f"Added {card_name} to new hand {new_hand}")
                
                # Update persistent card data
                self.card_data['hand'] = new_hand if new_hand != "No ROI" else None
                self.parent_window.persistent_cards[self.card_key] = self.card_data
                
                # Update display
                if hasattr(self.parent_window, 'update_detected_cards_display'):
                    self.parent_window.update_detected_cards_display()
                
                QMessageBox.information(
                    self.parent_window,
                    "Hand Assignment Updated",
                    f"Card '{card_name}' moved from '{current_hand}' to '{new_hand}'"
                )
                
            except Exception as e:
                print(f"Error editing hand: {e}")
                QMessageBox.warning(self.parent_window, "Edit Error", f"Error updating hand: {str(e)}")
    
    def edit_card_name(self):
        """Edit the card name (only for manual cards)"""
        if not (self.card_data.get('manual_label', False) or self.card_data.get('manual', False)):
            QMessageBox.warning(
                self.parent_window,
                "Cannot Edit",
                "Only manually labeled cards can have their names edited."
            )
            return
        
        current_name = self.card_data['name']
        
        new_name, ok = QInputDialog.getText(
            self.parent_window,
            "Edit Card Name",
            f"Enter new name for card:\n\nCurrent: {current_name}\n\n"
            "Format: [rank][suit] (e.g., 'as', '2h', 'kd', 'js')",
            text=current_name
        )
        
        if ok and new_name and new_name != current_name:
            try:
                # Update card counter
                if hasattr(self.parent_window, 'cards_counter'):
                    if current_name in self.parent_window.cards_counter:
                        self.parent_window.cards_counter[current_name] = max(0, self.parent_window.cards_counter[current_name] - 1)
                        if self.parent_window.cards_counter[current_name] == 0:
                            del self.parent_window.cards_counter[current_name]
                    
                    self.parent_window.cards_counter[new_name] = self.parent_window.cards_counter.get(new_name, 0) + 1
                
                # Update blackjack hand
                hand_name = self.card_data.get('hand')
                if hand_name and hasattr(self.parent_window, 'blackjack_game') and hand_name in self.parent_window.blackjack_game.hands:
                    hand = self.parent_window.blackjack_game.hands[hand_name]
                    # Remove old card
                    for card in hand.cards[:]:
                        if str(card).lower() == current_name.lower():
                            hand.cards.remove(card)
                            break
                    # Add new card
                    self.parent_window.blackjack_game.add_card_to_hand(hand_name, new_name)
                
                # Update persistent card data
                self.card_data['name'] = new_name
                self.parent_window.persistent_cards[self.card_key] = self.card_data
                
                # Update manual labels
                if hasattr(self.parent_window, 'manual_labels'):
                    for label in self.parent_window.manual_labels:
                        if label.get('class_name') == current_name:
                            label['class_name'] = new_name
                            break
                
                # Update displays
                if hasattr(self.parent_window, 'update_detected_cards_display'):
                    self.parent_window.update_detected_cards_display()
                if hasattr(self.parent_window, 'update_manual_cards_display'):
                    self.parent_window.update_manual_cards_display()
                
                QMessageBox.information(
                    self.parent_window,
                    "Card Name Updated",
                    f"Card name changed from '{current_name}' to '{new_name}'"
                )
                
            except Exception as e:
                print(f"Error editing card name: {e}")
                QMessageBox.warning(self.parent_window, "Edit Error", f"Error updating card name: {str(e)}")
    
    def view_card_details(self):
        """Show detailed information about the card"""
        card_name = self.card_data['name']
        is_manual = self.card_data.get('manual_label', False) or self.card_data.get('manual', False)
        confidence = self.card_data.get('confidence', 0)
        position = self.card_data.get('position', (0, 0))
        hand_name = self.card_data.get('hand', 'No ROI')
        box = self.card_data.get('box', (0, 0, 0, 0))
        
        details = f"""CARD DETAILS

Card Name: {card_name}
Type: {'Manual Label' if is_manual else 'Auto-Detected'}
Confidence: {confidence:.3f}
Position: ({position[0]}, {position[1]})
Bounding Box: {box}
Assigned Hand: {hand_name or 'No ROI'}
Class ID: {self.card_data.get('class_id', 'N/A')}
Stack Number: {self.card_data.get('stack_num', 0)}
Card Key: {self.card_key}"""
        
        QMessageBox.information(
            self.parent_window,
            f"Card Details - {card_name}",
            details
        )


class CardActionDialog(QDialog):
    def __init__(self, card_name, is_manual, hand_name, parent=None):
        super().__init__(parent)
        
        self.selected_action = None
        
        self.setWindowTitle(f"Card Actions - {card_name}")
        self.setModal(True)
        self.resize(300, 250)
        
        # Create layout
        layout = QVBoxLayout(self)
        
        # Add description
        desc_label = QLabel(f"What would you like to do with card '{card_name}'?")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        details_label = QLabel(f"Type: {'Manual' if is_manual else 'Auto-detected'}\nHand: {hand_name}")
        layout.addWidget(details_label)
        
        # Add spacing
        layout.addSpacing(10)
        
        # Add buttons
        self.delete_btn = QPushButton("Delete Card")
        self.delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #dc3545;
                color: white;
                border: none;
                padding: 8px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #c82333;
            }
        """)
        self.delete_btn.clicked.connect(lambda: self.set_action_and_accept("delete"))
        layout.addWidget(self.delete_btn)
        
        self.edit_hand_btn = QPushButton("Change Hand Assignment")
        self.edit_hand_btn.setStyleSheet("""
            QPushButton {
                background-color: #17a2b8;
                color: white;
                border: none;
                padding: 8px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #138496;
            }
        """)
        self.edit_hand_btn.clicked.connect(lambda: self.set_action_and_accept("edit_hand"))
        layout.addWidget(self.edit_hand_btn)
        
        if is_manual:
            self.edit_name_btn = QPushButton("Edit Card Name")
            self.edit_name_btn.setStyleSheet("""
                QPushButton {
                    background-color: #28a745;
                    color: white;
                    border: none;
                    padding: 8px;
                    border-radius: 4px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #218838;
                }
            """)
            self.edit_name_btn.clicked.connect(lambda: self.set_action_and_accept("edit_name"))
            layout.addWidget(self.edit_name_btn)
        
        self.details_btn = QPushButton("View Details")
        self.details_btn.setStyleSheet("""
            QPushButton {
                background-color: #ffc107;
                color: black;
                border: none;
                padding: 8px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #e0a800;
            }
        """)
        self.details_btn.clicked.connect(lambda: self.set_action_and_accept("view_details"))
        layout.addWidget(self.details_btn)
        
        # Add spacing
        layout.addSpacing(10)
        
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setStyleSheet("""
            QPushButton {
                background-color: #6c757d;
                color: white;
                border: none;
                padding: 8px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #5a6268;
            }
        """)
        self.cancel_btn.clicked.connect(self.reject)
        layout.addWidget(self.cancel_btn)
    
    def set_action_and_accept(self, action):
        self.selected_action = action
        self.accept()