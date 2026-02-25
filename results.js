// results.js

document.addEventListener('DOMContentLoaded', async () => {
    const classificationResultEl = document.getElementById('classification-result');
    const clusteringResultEl = document.getElementById('clustering-result');
    const regressionResultEl = document.getElementById('regression-result');
    const classificationCard = document.getElementById('classification-card');
    const conclusionBox = document.getElementById('conclusion-box');
    const conclusionText = document.getElementById('conclusion-text');

    // Retrieve the customer data from sessionStorage
    const customerDataString = sessionStorage.getItem('customerDataForAnalysis');

    if (!customerDataString) {
        // Handle case where no data is found
        document.querySelector('.results-container h1').textContent = 'No Data Found';
        document.querySelector('.subtitle').textContent = 'Please go back and enter customer details first.';
        return;
    }

    const customerData = JSON.parse(customerDataString);
    // Add a placeholder for salary for the backend
    customerData.EstimatedSalary = 0; 

    try {
        // Send the data to the Flask backend
        const response = await fetch('http://127.0.0.1:5000/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(customerData)
        });

        if (!response.ok) { throw new Error(`HTTP error! Status: ${response.status}`); }

        const result = await response.json();

        // Populate the results on the page
        classificationResultEl.innerHTML = `${result.classification.text} <span>(${result.classification.confidence})</span>`;
        clusteringResultEl.textContent = result.clustering.segment;
        regressionResultEl.textContent = result.regression.predicted_salary;
        
        // Style the main classification card
        classificationResultEl.classList.add(result.classification.status);
        classificationCard.classList.add(result.classification.status);

        // Generate and display the final conclusion
        if (result.classification.status === 'churn') {
            conclusionText.textContent = `This customer belongs to the "${result.clustering.segment}" segment and is at high risk of churning. Their estimated salary is ${result.regression.predicted_salary}. Immediate retention strategies are recommended.`;
        } else {
            conclusionText.textContent = `This customer is a stable member of the "${result.clustering.segment}" segment. With an estimated salary of ${result.regression.predicted_salary}, they are predicted to remain with the bank.`;
        }
        conclusionBox.classList.remove('hidden');

    } catch (error) {
        document.querySelector('.results-container h1').textContent = 'Analysis Failed';
        document.querySelector('.subtitle').textContent = 'Could not connect to the AI model. Please ensure the backend server is running and try again.';
        console.error('Error during analysis:', error);
    }
});