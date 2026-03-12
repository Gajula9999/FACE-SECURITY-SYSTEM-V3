setInterval(() => {
    fetch('/status')
        .then(r => r.json())
        .then(d => {
            document.getElementById('person-count').textContent = d.count || 0;
            const tbody = document.getElementById('student-table');
            if (!d.students || d.students.length === 0) {
                tbody.innerHTML = '<tr><td colspan="3" style="text-align:center; color:#666;">No faces detected</td></tr>';
            } else {
                tbody.innerHTML = d.students.map(s => 
                    `<tr>
                        <td>${s.id}</td>
                        <td>${s.name}</td>
                        <td class="status">${s.status}</td>
                    </tr>`
                ).join('');
            }
        })
        .catch(e => console.log('Status update failed:', e));
}, 500);
