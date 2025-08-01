import streamlit as st
import os
import shutil
from PIL import Image

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# Import modules
from src.data_preparation import DataPreparation
from src.indexing import FaceIndexing
from src.query import FaceQuery

# Page config
st.set_page_config(
    page_title="Face Attendance System",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main > div {
    padding-top: 1rem;
}
.stButton > button {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-radius: 20px;
    border: none;
    padding: 0.5rem 1rem;
    font-weight: bold;
}
.metric-card {
    background: white;
    padding: 1rem;
    border-radius: 10px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    text-align: center;
}
.face-result {
    background: #f8f9fa;
    padding: 1rem;
    border-radius: 10px;
    margin: 0.5rem 0;
    border-left: 4px solid #667eea;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_system():
    """Initialize face query system."""
    return FaceQuery(dataset_name='attendance')

def show_header(title, emoji="🎯"):
    """Display cute header."""
    st.markdown(f"""
    <div style="text-align: center; padding: 1rem; background: linear-gradient(90deg, #ff9a9e 0%, #fecfef 100%); border-radius: 10px; margin-bottom: 2rem;">
        <h1 style="color: white; margin: 0;">{emoji} {title}</h1>
    </div>
    """, unsafe_allow_html=True)

def main():
    """Main application."""
    show_header("Face Attendance System", "👥")

    # Initialize system
    query_system = initialize_system()

    # Sidebar
    with st.sidebar:
        st.markdown("### 🧭 Navigation")

        # Get system stats
        stats = query_system.get_system_stats()

        if stats['system_ready']:
            st.success("🟢 System Ready")
            st.metric("Total People", stats['total_people'])
            st.metric("Total Images", stats['total_images'])
        else:
            st.warning("🟡 System Not Ready")
            st.info("Upload dataset first!")

        st.markdown("---")

        # Settings
        st.markdown("### ⚙️ Settings")

        # Similarity threshold
        threshold = st.slider("Similarity Threshold", 0.0, 1.0, 0.7, 0.05)
        query_system.update_threshold(threshold)

        # IVF threshold setting
        st.markdown("### 🔧 Indexing Settings")
        current_ivf = stats.get('ivf_threshold', 500)

        ivf_options = [100, 200, 300, 500, 750, 1000, 1500, 2000]
        if current_ivf not in ivf_options:
            ivf_options.append(current_ivf)
            ivf_options.sort()

        selected_ivf = st.selectbox(
            "IVF Threshold",
            ivf_options,
            index=ivf_options.index(current_ivf),
            help="Number of images above which IVF indexing is used instead of Flat IP"
        )

        if selected_ivf != current_ivf:
            if st.button("Update IVF Threshold"):
                with st.spinner("Updating threshold..."):
                    success, message = query_system.update_ivf_threshold(selected_ivf)
                    if success:
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)

        # Display current index type
        if stats['system_ready']:
            st.info(f"Current Index: {stats['index_type']}")

    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📤 Upload Dataset", "🔍 Search Face",
                                      "👥 Manage People", "📊 Statistics"])

    # Tab 1: Upload Dataset
    with tab1:
        st.markdown("## 📤 Upload Dataset")

        # Create raw_images directory if not exists
        raw_images_dir = "data/raw_images"
        os.makedirs(raw_images_dir, exist_ok=True)

        uploaded_files = st.file_uploader(
            "Choose image files",
            type=['jpg', 'jpeg', 'png'],
            accept_multiple_files=True,
            help="Upload face images to build dataset"
        )

        if uploaded_files:
            st.success(f"✅ Selected {len(uploaded_files)} images")

            # Preview images
            if st.checkbox("👀 Preview Images"):
                cols = st.columns(min(len(uploaded_files), 5))
                for i, uploaded_file in enumerate(uploaded_files[:5]):
                    with cols[i]:
                        image = Image.open(uploaded_file)
                        st.image(image, caption=uploaded_file.name, use_column_width=True)

                if len(uploaded_files) > 5:
                    st.info(f"Showing first 5 images. Total: {len(uploaded_files)}")

            # Build dataset button
            if st.button("🚀 Build Dataset", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                try:
                    # Clear existing images
                    if os.path.exists(raw_images_dir):
                        shutil.rmtree(raw_images_dir)
                    os.makedirs(raw_images_dir)

                    # Save uploaded files
                    for i, uploaded_file in enumerate(uploaded_files):
                        file_path = os.path.join(raw_images_dir, uploaded_file.name)

                        # Ensure RGB format
                        image = Image.open(uploaded_file)
                        if image.mode != 'RGB':
                            image = image.convert('RGB')
                        image.save(file_path, 'JPEG', quality=95)

                        progress = (i + 1) / len(uploaded_files) * 0.5
                        progress_bar.progress(progress)
                        status_text.text(f"Saving {i+1}/{len(uploaded_files)}")

                    # Build system
                    status_text.text("🔄 Building face recognition system...")
                    success, message = query_system.build_system()

                    progress_bar.progress(1.0)

                    if success:
                        st.success(f"✅ {message}")
                        st.rerun()
                    else:
                        st.error(f"❌ {message}")

                except Exception as e:
                    st.error(f"❌ Error: {e}")

    # Tab 2: Search Face
    with tab2:
        st.markdown("## 🔍 Search Similar Faces")

        if not stats['system_ready']:
            st.warning("⚠️ Please upload dataset first!")
            return

        # Settings
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Number of Results", 1, 10, 5)
        with col2:
            st.metric("Current Threshold", f"{threshold:.2f}")

        # Upload query image
        uploaded_file = st.file_uploader(
            "Upload query image",
            type=['jpg', 'jpeg', 'png'],
            help="Upload an image to find similar faces"
        )

        if uploaded_file is not None:
            # Display query image
            col1, col2 = st.columns([1, 2])

            with col1:
                query_image = Image.open(uploaded_file)
                st.image(query_image, caption="Query Image", width=250)

            with col2:
                if st.button("🔍 Search", type="primary"):
                    with st.spinner("🔄 Searching..."):
                        results = query_system.search_face(query_image, top_k)

                        # Display query face
                        if results.get('query_face'):
                            st.markdown("### 👤 Detected Query Face")
                            st.image(results['query_face'], caption="Query Face", width=160)

                        if results['status'] == 'success':
                            st.success(f"✅ {results['message']}")

                            # Display results with face images
                            st.markdown("### 🎯 Search Results")

                            for i, result in enumerate(results['results']):
                                with st.container():
                                    st.markdown(f"""
                                    <div class="face-result">
                                    """, unsafe_allow_html=True)

                                    result_col1, result_col2, result_col3 = st.columns([1, 2, 1])

                                    with result_col1:
                                        rank_emoji = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "🏅"
                                        st.markdown(f"### {rank_emoji} #{i+1}")

                                        # Display result face image
                                        if result.get('face_image'):
                                            st.image(result['face_image'], width=120)
                                        else:
                                            st.markdown("📷 No face image")

                                    with result_col2:
                                        st.markdown(f"**👤 Name:** {result['name']}")
                                        st.markdown(f"**📊 Similarity:** {result['similarity_percentage']:.1f}%")

                                        confidence_color = {
                                            'High': '🟢', 'Medium': '🟡', 'Low': '🔴'
                                        }
                                        st.markdown(f"**🎯 Confidence:** {confidence_color[result['confidence']]} {result['confidence']}")

                                    with result_col3:
                                        st.progress(result['similarity_percentage'] / 100)

                                    st.markdown("</div>", unsafe_allow_html=True)
                                    st.divider()

                        elif results['status'] == 'no_matches':
                            st.warning("🤷‍♀️ No similar faces found. Try lowering the threshold.")

                        else:
                            st.error(f"❌ {results['message']}")

    # Tab 3: Manage People
    with tab3:
        st.markdown("## 👥 Manage People")

        if not stats['system_ready']:
            st.warning("⚠️ Please upload dataset first!")
            return

        # Sub-tabs
        subtab1, subtab2, subtab3, subtab4 = st.tabs(["➕ Add Person", "🗑️ Delete Person",
                                                      "✏️ Rename Person", "📋 View All"])

        # Add person
        with subtab1:
            st.markdown("### ➕ Add New Person")

            col1, col2 = st.columns(2)

            with col1:
                uploaded_file = st.file_uploader(
                    "Upload person image",
                    type=['jpg', 'jpeg', 'png'],
                    key="add_person"
                )

                if uploaded_file:
                    image = Image.open(uploaded_file)
                    st.image(image, caption="Person Image", width=250)

                    # Show detected face
                    try:
                        data_prep = DataPreparation()
                        face_crop = data_prep.detect_and_crop_face(image)
                        st.markdown("**Detected Face:**")
                        st.image(face_crop, caption="Face Crop", width=160)
                    except Exception as e:
                        st.warning(f"Face detection preview failed: {e}")

            with col2:
                person_name = st.text_input("Person Name", placeholder="Enter name")

                if uploaded_file and not person_name:
                    auto_name = os.path.splitext(uploaded_file.name)[0]
                    if st.button("🪄 Use filename"):
                        person_name = auto_name
                        st.rerun()

                if st.button("➕ Add Person", type="primary",
                           disabled=not (uploaded_file and person_name)):
                    with st.spinner("Adding person..."):
                        # Save temp file
                        temp_path = f"temp_{uploaded_file.name}"

                        # Ensure RGB format
                        image = Image.open(uploaded_file)
                        if image.mode != 'RGB':
                            image = image.convert('RGB')
                        image.save(temp_path, 'JPEG', quality=95)

                        success, message = query_system.add_person(temp_path, person_name)

                        # Cleanup
                        if os.path.exists(temp_path):
                            os.remove(temp_path)

                        if success:
                            st.success(f"✅ {message}")
                            st.rerun()
                        else:
                            st.error(f"❌ {message}")

        # Delete person
        with subtab2:
            st.markdown("### 🗑️ Delete Person")

            people_list = stats['people_list']

            if people_list:
                selected_person = st.selectbox("Select person to delete", people_list)

                # Show person's image if available
                person_image_path = None
                for ext in ['jpg', 'jpeg', 'png']:
                    potential_path = f"data/raw_images/{selected_person}.{ext}"
                    if os.path.exists(potential_path):
                        person_image_path = potential_path
                        break

                if person_image_path:
                    try:
                        person_image = Image.open(person_image_path)
                        st.image(person_image, caption=f"{selected_person}", width=200)
                    except:
                        st.warning("Could not display person's image")

                st.warning("⚠️ This action cannot be undone!")

                confirm = st.checkbox(f"I confirm to delete **{selected_person}**")

                if confirm and st.button("🗑️ Delete Person", type="secondary"):
                    with st.spinner("Deleting person..."):
                        success, message = query_system.delete_person(selected_person)

                        if success:
                            st.success(f"✅ {message}")
                            st.rerun()
                        else:
                            st.error(f"❌ {message}")
            else:
                st.info("No people in database")

        # Rename person
        with subtab3:
            st.markdown("### ✏️ Rename Person")

            people_list = stats['people_list']

            if people_list:
                col1, col2 = st.columns(2)

                with col1:
                    selected_person = st.selectbox("Select person to rename", people_list, key="rename_select")

                    # Show person's image
                    person_image_path = None
                    for ext in ['jpg', 'jpeg', 'png']:
                        potential_path = f"data/raw_images/{selected_person}.{ext}"
                        if os.path.exists(potential_path):
                            person_image_path = potential_path
                            break

                    if person_image_path:
                        try:
                            person_image = Image.open(person_image_path)
                            st.image(person_image, caption=f"Current: {selected_person}", width=200)
                        except:
                            st.warning("Could not display person's image")

                with col2:
                    new_name = st.text_input("New Name", placeholder="Enter new name")

                    if st.button("✏️ Rename Person", type="primary",
                               disabled=not (selected_person and new_name)):
                        with st.spinner("Renaming person..."):
                            success, message = query_system.rename_person(selected_person, new_name)

                            if success:
                                st.success(f"✅ {message}")
                                st.rerun()
                            else:
                                st.error(f"❌ {message}")

            else:
                st.info("No people in database")

        # View all people
        with subtab4:
            st.markdown("### 📋 All People")

            people_list = stats['people_list']

            if people_list:
                # Search
                search_term = st.text_input("🔍 Search", placeholder="Search people...")

                if search_term:
                    filtered_people = [p for p in people_list if search_term.lower() in p.lower()]
                else:
                    filtered_people = people_list

                # Display people with images
                st.markdown(f"**Found {len(filtered_people)} people:**")

                cols_per_row = 4
                for i in range(0, len(filtered_people), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, person in enumerate(filtered_people[i:i+cols_per_row]):
                        with cols[j]:
                            # Try to display person's image
                            image_path = None
                            for ext in ['jpg', 'jpeg', 'png']:
                                potential_path = f"data/raw_images/{person}.{ext}"
                                if os.path.exists(potential_path):
                                    image_path = potential_path
                                    break

                            if image_path:
                                try:
                                    image = Image.open(image_path)
                                    st.image(image, caption=person, use_column_width=True)
                                except:
                                    st.markdown(f"👤 **{person}**")
                            else:
                                st.markdown(f"👤 **{person}**")
            else:
                st.info("No people in database")

    # Tab 4: Statistics
    with tab4:
        st.markdown("## 📊 System Statistics")

        # Overview cards
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total People", stats['total_people'])
        with col2:
            st.metric("Total Images", stats['total_images'])
        with col3:
            st.metric("Index Type", stats['index_type'])
        with col4:
            status = "Ready" if stats['system_ready'] else "Not Ready"
            st.metric("System Status", status)

        # Additional metrics
        if stats['system_ready']:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("IVF Threshold", stats['ivf_threshold'])
            with col2:
                st.metric("Similarity Threshold", f"{threshold:.2f}")

        # People gallery with face detection
        if stats['people_list']:
            st.markdown("### 👥 People Gallery")

            people_list = stats['people_list']
            cols_per_row = 6

            for i in range(0, len(people_list), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, person in enumerate(people_list[i:i+cols_per_row]):
                    with cols[j]:
                        # Try to show image
                        image_path = None
                        for ext in ['jpg', 'jpeg', 'png']:
                            potential_path = f"data/raw_images/{person}.{ext}"
                            if os.path.exists(potential_path):
                                image_path = potential_path
                                break

                        if image_path:
                            try:
                                image = Image.open(image_path)
                                st.image(image, caption=person, use_column_width=True)
                            except:
                                st.markdown(f"""
                                <div class="metric-card">
                                    <h4>👤</h4>
                                    <p>{person}</p>
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="metric-card">
                                <h4>👤</h4>
                                <p>{person}</p>
                            </div>
                            """, unsafe_allow_html=True)

        # System actions
        st.markdown("---")
        st.markdown("### ⚙️ System Actions")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("🔄 Refresh System"):
                st.cache_resource.clear()
                st.rerun()

        with col2:
            if stats['people_list']:
                people_text = "\n".join(f"{i+1}. {person}" for i, person in enumerate(stats['people_list']))
                st.download_button(
                    "📥 Download People List",
                    people_text,
                    file_name="people_list.txt",
                    mime="text/plain"
                )

if __name__ == "__main__":
    main()
