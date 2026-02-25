// script.js

document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');

    form.addEventListener('submit', (event) => {
        event.preventDefault(); // Stop the form from submitting the traditional way

        const data = {
            CreditScore: parseInt(document.getElementById('CreditScore').value),
            Geography: document.getElementById('Geography').value,
            Gender: document.getElementById('Gender').value,
            Age: parseInt(document.getElementById('Age').value),
            Tenure: parseInt(document.getElementById('Tenure').value),
            Balance: parseFloat(document.getElementById('Balance').value),
            NumOfProducts: parseInt(document.getElementById('NumOfProducts').value),
            HasCrCard: parseInt(document.getElementById('HasCrCard').value),
            IsActiveMember: parseInt(document.getElementById('IsActiveMember').value)
        };
        
        // Basic validation
        if (Object.values(data).some(val => val === null || (typeof val !== 'string' && isNaN(val)))) {
            alert('Please fill in all fields with valid information.');
            return;
        }

        // Save the data to sessionStorage to pass it to the next page
        sessionStorage.setItem('customerDataForAnalysis', JSON.stringify(data));
        
        // Redirect to the results page
        window.location.href = 'results.html';
    });
});